#!/bin/bash
# What the post-training quantization jobs (ovlm-ptq-*) of the last days are doing or did, from Slurm's accounting,
# their logs and the exports. Read-only: it submits and changes nothing.
#
#   bash scripts/slurm/ptq_status.sh [--study ptq] [--days 2] [--last <n>] [--job <id>] [--lines 15]
#   watch -n 60 bash scripts/slurm/ptq_status.sh --job <id>     # a running job, refreshed
#
# 1. One block per job (every attempt, oldest first; a retry has the same name and continues where the previous
#    attempt stopped): its state, exit code, run time against its time limit and partition, then its GPU processes (its
#    pack file, $SLURM_LOG_DIR/packs/<job name>.txt): the source run, the exports it makes (<format>:<method>), and the
#    lines scripts/ptq.py wrote to the process's log ($SLURM_LOG_DIR/<process>-<id>.out): the calibration and val sets,
#    then one line per export, printed when it is written ("<source export> -> <quantized export> (<seconds> s; export
#    check ...; val fid_lm_cos <float> -> <quantized>)"). An export is written whole, at its end: between two lines the
#    process is computing (GPTQ ~8.4 s x L^2 per export, ~17.5 s x L^2 with quantized activations; Qronos ~22 / ~57 s x
#    L^2: scripts/slurm/ptq_packs.py). A running job also shows how long ago each log was last written, and its last line
#    when that is not one of these lines (e.g. an error). A job that ended otherwise than COMPLETED shows the end of its
#    log and of each process's log: the cause (e.g. "CANCELLED ... DUE TO TIME LIMIT").
# 2. The PTQ runs of those jobs now: complete (students/<run>/student.safetensors, written after all its exports: its
#    evaluations can run) or not, with the exports it has (trajectories/<run>/step_*).
#
# Options: --study <study> (jobs ovlm-ptq-<study>-*; default every study), --days <n> (default 2), --last <n> (only the
# n latest jobs), --job <id> (that job only), --lines <n> (log lines, default 15).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -n "${ONBOARD_VLM_OUT:-}" ] || source "$HERE/../paths.sh" >/dev/null
OUT="$ONBOARD_VLM_OUT"
LOGS="${SLURM_LOG_DIR:-$OUT/slurm}"
PACKS="$LOGS/packs"
STUDY="" DAYS=2 LAST=0 LINES=15 JOB=""
while [ $# -gt 0 ]; do
  case "$1" in
    --study) STUDY="$2"; shift 2 ;;
    --days) DAYS="$2"; shift 2 ;;
    --last) LAST="$2"; shift 2 ;;
    --lines) LINES="$2"; shift 2 ;;
    --job) JOB="$2"; shift 2 ;;
    *) echo "unknown option $1 (--study, --days, --last, --job, --lines)" >&2; exit 2 ;;
  esac
done
for v in "$DAYS" "$LAST" "$LINES" ${JOB:+"$JOB"}; do [[ "$v" =~ ^[0-9]+$ ]] || { echo "--days / --last / --job / --lines take whole numbers" >&2; exit 2; }; done
ME="${USER:-$(id -un)}"
PREFIX="ovlm-ptq-${STUDY:+$STUDY-}"

# JobID|JobName|Partition|State|ExitCode|Elapsed|Timelimit, one line per job (allocations only), oldest first
JOBS="$(sacct -X -n -P -u "$ME" -S "now-${DAYS}days" ${JOB:+-j "$JOB"} -o JobID,JobName,Partition,State,ExitCode,Elapsed,Timelimit 2>/dev/null \
  | awk -F'|' -v p="$PREFIX" 'index($2, p) == 1' | sort -t'|' -k1,1n)"
[ "$LAST" -eq 0 ] || [ -z "$JOBS" ] || JOBS="$(tail -n "$LAST" <<< "$JOBS")"
if [ -z "$JOBS" ]; then
  echo "no ${PREFIX}* jobs in the last $DAYS day(s)${JOB:+ with id $JOB} (sacct)"; exit 0
fi

arg() { awk -v k="$1" '{ for (i = 1; i < NF; i++) if ($i == k) { print $(i + 1); exit } }' <<< "$2"; }
active() { case "$1" in RUNNING*|PENDING*|REQUEUED*|CONFIGURING*|COMPLETING*) return 0 ;; esac; return 1; }
NOW="$(date +%s)"
RUNS=()
while IFS='|' read -r id name part state code elapsed tlimit; do
  echo "== job $id $name: $state (exit $code), ran $elapsed of $tlimit on $part"
  if [ -f "$PACKS/$name.runs" ]; then
    while read -r r; do [ -z "$r" ] || [[ " ${RUNS[*]} " == *" $r "* ]] || RUNS+=("$r"); done < "$PACKS/$name.runs"
  fi
  log="$LOGS/$name-$id.out"
  case "$state" in PENDING*) ;; *) [ -f "$log" ] || echo "   no log ($log): it never started" ;; esac
  if [ ! -f "$PACKS/$name.txt" ]; then
    echo "   processes: unknown (no $PACKS/$name.txt)"
  else
    while read -r pname _ rest; do
      [ -n "$pname" ] || continue
      plan="$(arg --plan "$rest")"
      echo "   process $pname: $(arg --runs "$rest") -> ${plan//,/, }"
      plog="$LOGS/$pname-$id.out"
      [ -f "$plog" ] || continue
      grep -E '^\[ptq\]' "$plog" | sed 's/^/     /'
      if [[ "$state" == RUNNING* ]]; then
        echo "     (log last written $(( (NOW - $(stat -c %Y "$plog")) / 60 )) min ago)"
        last="$(tail -n 1 "$plog")"
        [ -z "$last" ] || [[ "$last" == "[ptq]"* ]] || echo "     last line: $last"
      elif ! active "$state" && [[ "$state" != COMPLETED* ]]; then
        echo "     end of $plog:"; tail -n "$LINES" "$plog" | sed 's/^/     | /'
      fi
    done < "$PACKS/$name.txt"
  fi
  if [ -f "$log" ] && ! active "$state" && [[ "$state" != COMPLETED* ]]; then
    echo "   end of $log:"; tail -n "$LINES" "$log" | sed 's/^/   | /'
  fi
done <<< "$JOBS"

[ ${#RUNS[@]} -gt 0 ] || exit 0
echo
echo "== their PTQ runs now (complete: students/<run>/student.safetensors, written after all its exports; then it can be evaluated)"
for r in "${RUNS[@]}"; do
  n="$(find "$OUT/trajectories/$r" -mindepth 2 -maxdepth 2 -path '*/step_*/student.safetensors' 2>/dev/null | wc -l)"
  if [ -f "$OUT/students/$r/student.safetensors" ]; then
    echo "   complete      $r ($n export(s))"
  else
    echo "   not complete  $r ($n export(s) so far)"
  fi
done

#!/bin/bash
# What happened to the evaluation jobs (ovlm-eval-*) of the last days, from Slurm's accounting, their logs and the result
# files. Read-only: it submits and changes nothing.
#
#   bash scripts/slurm/eval_status.sh [--study ptq] [--days 2] [--last <n>] [--only <student pattern>] [--job <id>] [--lines 15]
#   watch -n 30 bash scripts/slurm/eval_status.sh --job <id> --lines 1     # a running job, refreshed: its benchmarks so far
#                                                                          # and the progress of the one it is on
#
# 1. One block per job (every attempt; oldest first): its state, exit code, run time against its time limit, partition,
#    the students it evaluates (its pack file, $SLURM_LOG_DIR/packs/<job name>.txt) and the lines scripts/trajectory_eval.py
#    wrote to its log ($SLURM_LOG_DIR/<job name>-<id>.out): what it had to run, then one line per benchmark,
#    "ok (<minutes> min on GPU ...)" or "FAILED (..., see <the benchmark's log>)". A job that ended otherwise than
#    COMPLETED also shows the end of its log: the cause (e.g. "CANCELLED ... DUE TO TIME LIMIT").
# 2. Each of those students now (its last export, step_*): the benchmarks with a result, and those that were started
#    but have none (failed, or cut off by the time limit; with the end of their own log: the error). Running the student
#    again runs only the benchmarks without a result.
#
# Options: --study <study> (jobs ovlm-eval-<study>-*; default every study), --days <n> (default 2), --last <n> (only the
# n latest jobs), --only <pattern> (jobs evaluating a student whose name contains it), --job <id> (that job only),
# --lines <n> (log lines, default 15).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -n "${ONBOARD_VLM_OUT:-}" ] || source "$HERE/../paths.sh" >/dev/null
OUT="$ONBOARD_VLM_OUT"
LOGS="${SLURM_LOG_DIR:-$OUT/slurm}"
PACKS="$LOGS/packs"
STUDY="" DAYS=2 LAST=0 ONLY="" LINES=15 JOB=""
while [ $# -gt 0 ]; do
  case "$1" in
    --study) STUDY="$2"; shift 2 ;;
    --days) DAYS="$2"; shift 2 ;;
    --last) LAST="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --lines) LINES="$2"; shift 2 ;;
    --job) JOB="$2"; shift 2 ;;
    *) echo "unknown option $1 (--study, --days, --last, --only, --job, --lines)" >&2; exit 2 ;;
  esac
done
for v in "$DAYS" "$LAST" "$LINES" ${JOB:+"$JOB"}; do [[ "$v" =~ ^[0-9]+$ ]] || { echo "--days / --last / --job / --lines take whole numbers" >&2; exit 2; }; done
ME="${USER:-$(id -un)}"
PREFIX="ovlm-eval-${STUDY:+$STUDY-}"

# JobID|JobName|Partition|State|ExitCode|Elapsed|Timelimit, one line per job (allocations only), oldest first
JOBS="$(sacct -X -n -P -u "$ME" -S "now-${DAYS}days" ${JOB:+-j "$JOB"} -o JobID,JobName,Partition,State,ExitCode,Elapsed,Timelimit 2>/dev/null \
  | awk -F'|' -v p="$PREFIX" 'index($2, p) == 1' | sort -t'|' -k1,1n)"
students_of() { [ -f "$PACKS/$1.txt" ] && awk '{ print $1 }' "$PACKS/$1.txt" | sort -u; }
if [ -n "$ONLY" ] && [ -n "$JOBS" ]; then
  JOBS="$(while IFS='|' read -r id name rest; do
    if students_of "$name" | grep -F -- "$ONLY" >/dev/null; then echo "$id|$name|$rest"; fi
  done <<< "$JOBS")"
fi
[ "$LAST" -eq 0 ] || [ -z "$JOBS" ] || JOBS="$(tail -n "$LAST" <<< "$JOBS")"
if [ -z "$JOBS" ]; then
  echo "no ${PREFIX}* jobs in the last $DAYS day(s)${JOB:+ with id $JOB}${ONLY:+ evaluating a student matching '$ONLY'} (sacct)"; exit 0
fi

declare -A RUNNING=()
STUDENTS=()
while IFS='|' read -r id name part state code elapsed tlimit; do
  echo "== job $id $name: $state (exit $code), ran $elapsed of $tlimit on $part"
  mapfile -t ss < <(students_of "$name")
  if [ ${#ss[@]} -gt 0 ]; then
    echo "   students: ${ss[*]}"
    for s in "${ss[@]}"; do
      [[ " ${STUDENTS[*]} " == *" $s "* ]] || STUDENTS+=("$s")
      case "$state" in RUNNING*|PENDING*|REQUEUED*|CONFIGURING*|COMPLETING*) RUNNING[$s]=1 ;; esac
    done
  else
    echo "   students: unknown (no $PACKS/$name.txt)"
  fi
  log="$LOGS/$name-$id.out"
  if [ ! -f "$log" ]; then
    case "$state" in PENDING*) ;; *) echo "   no log ($log): it never started" ;; esac
    continue
  fi
  grep -E '^\[trajectory_eval\]' "$log" | sed 's/^/   /'
  case "$state" in
    COMPLETED*|RUNNING*|PENDING*|REQUEUED*|CONFIGURING*|COMPLETING*) ;;
    *) echo "   end of $log:"; tail -n "$LINES" "$log" | sed 's/^/   | /' ;;
  esac
done <<< "$JOBS"

[ ${#STUDENTS[@]} -gt 0 ] || exit 0
echo
echo "== these students now (their last export; a student is evaluated again only on the benchmarks without a result)"
running=""; for s in "${!RUNNING[@]}"; do running+="$s "; done
python3 - "$OUT" "$LINES" "$running" "${STUDENTS[@]}" <<'PY'
import glob, json, os, re, sys

out, lines, running, students = sys.argv[1], int(sys.argv[2]), set(sys.argv[3].split()), sys.argv[4:]
for run in students:
    steps = sorted(glob.glob(os.path.join(out, "trajectories", run, "step_*")))
    if not steps:
        print(f"   {run}: no export (no {os.path.join(out, 'trajectories', run, 'step_*')})")
        continue
    step = steps[-1]
    have: dict[str, set[str]] = {}  # lmms output dir (eval/lmms, eval_vlm_<key>/lmms) -> benchmarks with a result
    for p in glob.glob(os.path.join(step, "eval*", "lmms*", "**", "*_results.json"), recursive=True):
        root = os.path.relpath(p, step).split(os.sep)[:2]
        try:
            have.setdefault("/".join(root), set()).update(json.load(open(p)).get("results", {}))
        except (OSError, ValueError, AttributeError):
            pass
    started = []  # (benchmark, lmms output dir, log): trajectory_eval's per-benchmark logs, eval/<vlm_<key>_>lmms_<task>.log
    for logf in sorted(glob.glob(os.path.join(step, "eval", "*.log"))):
        m = re.match(r"^(?:(vlm_[a-z0-9_]+?)_)?(lmms_blind|lmms)_(.+)\.log$", os.path.basename(logf))
        if m:
            started.append((m.group(3), f"eval{'_' + m.group(1) if m.group(1) else ''}/{m.group(2)}", logf))
    print(f"   {run} ({os.path.basename(step)}):")
    for root, ts in sorted(have.items()):
        print(f"     {root}: results for {len(ts)}: {', '.join(sorted(ts))}")
    if not have:
        print("     no benchmark result yet")
    for task, root, logf in started:
        if task in have.get(root, set()):
            continue
        why = "a job evaluating it is queued or running" if run in running else "failed, or cut off by the time limit"
        print(f"     {root}/{task}: started, NO RESULT ({why}); end of {logf}:")
        with open(logf, errors="replace") as f:
            for ln in f.read().splitlines()[-lines:]:
                print(f"       | {ln}")
PY

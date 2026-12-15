#!/bin/bash
# Evaluations on the debug partition, which takes at most 2 jobs per user (pending or running; CSCS' debug QOS): this
# keeps feeding it, one student per 30-minute job (each suite benchmark over the node's 4 GPUs, --lmms_dp), until every
# evaluation of the study is done. It runs on a login node; --background detaches it (it survives logging out).
# The six suite benchmarks take ~35 minutes that way: give it three at a time (--lmms-tasks chartqa,textvqa_val,cv_bench_3d,
# then pope,vizwiz_vqa_val,cv_bench_2d; docs/quantization.md, section 9).
#
#   bash scripts/slurm/debug_evals.sh --background --account <project> --study ptq --sizes ... [launcher options] -- <overrides>
#
# Options: those of submit_shrink_study.sh, which it runs (the evaluations it would submit; its own pre-flight check of
# the debug limit); it adds --eval-partition debug --per-node 1 --retries 1. Its own:
#   --background    run detached (nohup); prints the log file and the process id (stop it: kill <pid>)
#   --log <file>    the log with --background (default $SLURM_LOG_DIR/debug_evals-<study>-<date>.log)
#   --tries <n>     jobs per student at most (default 4): a job that ran out of time leaves its finished benchmarks,
#                   and the student is submitted again for the rest; after <n> jobs it is given up (see its logs)
#   --poll <s>      seconds between rounds (default 300)
#   --rounds <n>    stop after <n> rounds (default: when nothing is left)
# Every round: the launcher's dry run lists the evaluations still to run; those whose run is quantized / trained are
# submitted while debug has room; those waiting for a job elsewhere (e.g. PTQ on normal nodes, whose single exports may
# not fit 30 minutes) are submitted once it has finished. It stops when every evaluation is done (exit 0), or when the
# rest can never start here: given up, or waiting for jobs that are not submitted (exit 1).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
L="$HERE/submit_shrink_study.sh"
[ -n "${ONBOARD_VLM_OUT:-}" ] || source "$HERE/../paths.sh" >/dev/null
TRIES=4 POLL=300 ROUNDS=0 BG="" LOG="" OPTS=() EXTRA=() ALL=("$@") STUDY="study"
while [ $# -gt 0 ]; do
  case "$1" in
    --tries) TRIES="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --background) BG=1; shift ;;
    --log) LOG="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    --study) STUDY="$2"; OPTS+=("$1" "$2"); shift 2 ;;
    *) OPTS+=("$1"); shift ;;
  esac
done
for v in "$TRIES" "$POLL" "$ROUNDS"; do [[ "$v" =~ ^[0-9]+$ ]] || { echo "--tries / --poll / --rounds take whole numbers" >&2; exit 2; }; done
if [ -n "$BG" ]; then
  LOG="${LOG:-${SLURM_LOG_DIR:-.}/debug_evals-$STUDY-$(date +%y%m%d-%H%M%S).log}"
  mkdir -p "$(dirname "$LOG")"
  ARGS=(); skip=""
  for a in "${ALL[@]}"; do  # the same arguments without --background / --log <file>
    if [ -n "$skip" ]; then skip=""; continue; fi
    case "$a" in --background) continue ;; --log) skip=1; continue ;; esac
    ARGS+=("$a")
  done
  nohup bash "$0" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &  # ignores the hang-up of logging out
  echo "$!" > "$LOG.pid"
  echo "running in the background on $(hostname): pid $!; log $LOG"
  echo "  follow: tail -f $LOG"
  echo "  stop:   kill $!   (on $(hostname); the jobs it submitted keep running: squeue --me)"
  exit 0
fi

ME="${USER:-$(id -un)}"
MAX="${ONBOARD_VLM_DEBUG_MAX_JOBS:-2}"
DEBUG=(--eval-partition debug --per-node 1 --retries 1)
log() { echo "[$(date '+%F %T')] $*"; }
declare -A SENT=() GAVE=()
round=0
log "evaluations on debug, at most $MAX jobs there at a time, one student per job, at most $TRIES jobs per student"
while true; do
  round=$((round + 1))
  out="$(bash "$L" "${OPTS[@]}" "${DEBUG[@]}" --status -- "${EXTRA[@]}" 2>&1)"
  rc=$?
  if [ "$rc" -ne 0 ]; then log "the launcher's dry run failed (exit $rc):"; echo "$out" | tail -n 5; exit 1; fi
  # per evaluation it would submit: "<none | queued | unsubmitted> <run>": what it waits for (nothing, a queued job, a job not submitted)
  plan="$(awk '/^  submit   ovlm-eval-/ { w = ($0 !~ / after /) ? "none" : (($0 ~ / after </) ? "unsubmitted" : "queued"); next }
               /^           evaluates in / && w != "" { for (i = 4; i <= NF; i++) print w, $i; w = "" }' <<< "$out")"
  ready=(); waiting=0 orphan=0
  while read -r w r; do
    [ -n "$r" ] || continue
    case "$w" in
      none) if [ -n "${GAVE[$r]:-}" ]; then continue; fi
            if [ "${SENT[$r]:-0}" -ge "$TRIES" ]; then GAVE[$r]=1; log "given up: $r (still not evaluated after $TRIES jobs; see ${SLURM_LOG_DIR:-the Slurm logs}/ovlm-eval-*.out)"; continue; fi
            ready+=("$r") ;;
      queued) waiting=$((waiting + 1)) ;;
      *) orphan=$((orphan + 1)) ;;
    esac
  done <<< "$plan"
  queued="$(grep -c '^  queued   evaluation of ' <<< "$out" || true)"
  done_="$(sed -n 's/.*evaluation (run x VLM): \([0-9]*\) done.*/\1/p' <<< "$out" | tail -1)"
  have="$( (squeue -u "$ME" -h -o '%i %P' 2>/dev/null || true) | awk '$2 == "debug"' | wc -l)"
  log "round $round: ${done_:-?} done, $queued in the queue, ${#ready[@]} ready, $waiting waiting for queued jobs; $have of your jobs on debug"
  if [ ${#ready[@]} -eq 0 ] && [ "$queued" -eq 0 ] && [ "$waiting" -eq 0 ]; then
    if [ "$orphan" -gt 0 ] || [ ${#GAVE[@]} -gt 0 ]; then
      [ "$orphan" -eq 0 ] || log "$orphan evaluation(s) wait for jobs that are not submitted (training / PTQ): submit them (submit_shrink_study.sh) and run this again"
      [ ${#GAVE[@]} -eq 0 ] || log "given up: ${!GAVE[*]}"
      exit 1
    fi
    log "every evaluation is done"
    exit 0
  fi
  free=$((MAX - have))
  for r in "${ready[@]}"; do
    [ "$free" -gt 0 ] || break
    sub="$(bash "$L" "${OPTS[@]}" "${DEBUG[@]}" --only "${r%_s*}" --seeds "${r##*_s}" -- "${EXTRA[@]}" 2>&1)"
    if grep -q '^  submit   ovlm-eval-.* -> jobs ' <<< "$sub"; then
      SENT[$r]=$(( ${SENT[$r]:-0} + 1 ))
      log "submitted $r (job ${SENT[$r]} of at most $TRIES): $(sed -n 's/^  submit   \(ovlm-eval-[^ ]*\) -> jobs \(.*\)$/\1, job \2/p' <<< "$sub")"
      free=$((free - 1))
    else
      log "not submitted: $r"; grep -E 'FAILED|nothing submitted|error' <<< "$sub" | head -n 3
      break  # debug is full (a job of yours elsewhere) or sbatch refused: the next round tries again
    fi
  done
  if [ "$ROUNDS" -gt 0 ] && [ "$round" -ge "$ROUNDS" ]; then log "stopped after $round round(s) (--rounds)"; exit 0; fi
  sleep "$POLL"
done

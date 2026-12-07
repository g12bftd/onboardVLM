#!/usr/bin/env bash
# Submit a controlled study: one training run per (configuration, seed) on one GPU, four runs per node job
# (scripts/slurm/run_pack.sbatch; the longest runs share a node), each run followed (afterok on its node job) by the
# evaluation of its trajectory exports (scripts/trajectory_eval.py: E1 / E2 / E3 on every export, the full general suite on the
# last), plus the teacher references (and the blind floor of the general suite) in every VLM involved.
# Prints the plot and table commands at the end. The order of the studies: docs/methods.md ("Building up").
# Loads scripts/paths.sh itself (unless $ONBOARD_VLM_OUT is set) and runs its Python with the onboardvlm conda env.
#
#   bash scripts/slurm/submit_shrink_study.sh --account <project> --study <study> [--seeds 0,1,2] [--dry-run] [-- <hydra overrides>]
#
# Every run starts from the simplest recipe (+experiment=lit/base): student 8 x 768 from the teacher (--student),
# whole images at 280 tokens (--input full280), one MSE term in the LM-input space (--objective mse), no mixup,
# lr 0.001 (--lr). A study changes one factor of it; the flags carry what earlier studies selected.
#   references  no training: the teacher in every VLM of --eval-vlms (ceiling) and the blind floor
#   identity    the teacher itself as the student (16 x 768): does training keep it exact? (pipeline check, 1 seed)
#   lr          learning rate {1e-4, 3e-4, 1e-3} of the simplest recipe (chosen on the val split, 1 seed)
#   target      where to match: vision tokens (mseV, one student for both VLMs) | E2B's | E4B's LM-input space;
#               every student evaluated in both VLMs
#   input       full280 -> full (every budget) -> aspect (aspect-ratio coverage) -> crop (scale augmentation)
#   objective   mse -> fm (+ cosine); md, fm_md (token relations, Hao et al.); fm_fmL, fm_mdL (+ intermediate layers)
#   md_scale    fm_md with the relation weights x {1, 10, 100, 1000} (1 seed; choose on held-out data)
#   mixup       --objective without / with consistent mixup (Beyer et al.)
#   multiplex   weight sharing (MiniViT): same weights {8 x 1, 16 x 2 none | linear | dwconv}, same depth {8 x 1, 8 x 2, 4 x 1}
#   grid        the size axis: every (layers, width) of --depths x --widths (default {2,4,8,12,16} x {256,384,512,768};
#               16 x 768 is the teacher itself = the identity check), from the teacher, with the current recipe
#   depth / width   one row / column of it (--student gives the other size); init: teacher vs random init (8 x 384)
#
#   checks      no training: what the scores are checked against (scripts/check_study.py reads them): every benchmark
#               of --lmms-tasks (default: six) answered with a constant (lmms-eval's dummy model: yes, no,
#               unanswerable, A-D) and lmms-eval's own Gemma 4 on every question (the harness check)
#
# --init random (studies built from lit/base, e.g. grid): the same configurations with a randomly initialised student
# (student.init=random), named <name>-random_s<seed>. Before training, every new run's overrides are compared with
# those of the seed-0, teacher-initialised run of its configuration (its .hydra/overrides.yaml): they may differ only in
# seed, student.init and experiment_name, otherwise nothing is submitted (--allow-recipe-change to train anyway).
#
# Time limits: every job is a chain of --retries attempts (default 3; --dependency=afternotok on the earlier ones), so
# a timed-out or failed job is followed by the next attempt, which continues: run_pack.sbatch skips trained runs and
# resumes interrupted ones from their last checkpoint; trajectory_eval.py skips finished evaluations. An evaluation job
# waits for its training job's attempts (afterany) and evaluates only finished runs (--require_trained); evaluations
# are grouped like training, up to --per-node runs per job. --lmms-tasks picks the suite benchmarks (names or sets of
# onboard_vlm/eval/suites.py TASK_SETS, e.g. six); --first-seeds 0 evaluates the first export only on seed 0 (a
# teacher-initialised student is the same at step 0 for every seed: scripts/check_study.py checks it).
# --status (= --dry-run) prints, per run and evaluation, done / queued / to submit, and the counts.
#
# --teacher gemma4_e2b | gemma4_e4b: the LM-input space distilled into (in every run name); --eval-vlms e2b,e4b also
# evaluates every student in the other VLM (E3 + general suite, in eval_vlm_<key>/); --only '<glob>' keeps the
# configurations whose run name matches. Re-running is safe: finished runs ($ONBOARD_VLM_OUT/students/<run_id>) and
# finished evaluations are skipped, queued or running jobs of the same name are reused. Overrides after `--` go to
# every training run (e.g. -- allow_missing_sources=true). --list prints "<run name>|<overrides>" per configuration.
set -euo pipefail
[ -n "${ONBOARD_VLM_OUT:-}" ] || source "$(cd "$(dirname "$0")/.." && pwd)/paths.sh" >/dev/null  # the paths, unless already sourced
ACCOUNT="" STUDY="" SEEDS="0,1,2" TIME="24:00:00" EVAL_TIME="24:00:00" DRY="" LIST="" TEACHER_CFG="gemma4_e2b"
LIT_STUDENT="8 768" LIT_OBJECTIVE="mse" LIT_INPUT="full280" LIT_LR="0.001" MD_SCALE="1.0" LMMS_STEPS="last" EVALS="e1,e2,e3,lmms"
EVAL_VLMS="" ONLY="*" DEPTHS="2 4 8 12 16" WIDTHS="256 384 512 768" PER_NODE=4
LIT_INIT="teacher" RETRIES=3 LMMS_TASKS="" FIRST_SEEDS="" ALLOW_RECIPE=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --account) ACCOUNT="$2"; shift 2 ;;
    --study) STUDY="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --eval-time) EVAL_TIME="$2"; shift 2 ;;
    --teacher) TEACHER_CFG="$2"; shift 2 ;;          # gemma4_e2b | gemma4_e4b: the LM-input space distilled into
    --eval-vlms) EVAL_VLMS="$2"; shift 2 ;;          # e.g. e2b,e4b: also evaluate every student in these VLMs
    --only) ONLY="$2"; shift 2 ;;                    # globs over run names, comma-separated (any matches)
    --depths) DEPTHS="${2//,/ }"; shift 2 ;;         # grid / depth study: layers (default 2 4 8 12 16)
    --widths) WIDTHS="${2//,/ }"; shift 2 ;;         # grid / width study: hidden sizes, multiples of 64 (default 256 384 512 768)
    --student) LIT_STUDENT="$2"; shift 2 ;;          # "<layers> <width>" (default 8 768: half the teacher's layers)
    --objective) LIT_OBJECTIVE="$2"; shift 2 ;;      # objective of every study but objective / target (config/objective/)
    --input) LIT_INPUT="$2"; shift 2 ;;              # input recipe of every study but input (config/input/)
    --lr) LIT_LR="$2"; shift 2 ;;                    # learning rate, as a decimal (0.0003), of every study but lr
    --md-scale) MD_SCALE="$2"; shift 2 ;;            # MD weight scale of the objective / multiplex studies (a decimal, e.g. 10.0)
    --evals) EVALS="$2"; shift 2 ;;                  # trajectory evaluations (drop lmms to skip the full general suite)
    --lmms-steps) LMMS_STEPS="$2"; shift 2 ;;        # exports that get the full general suite: last | first,last | all
    --per-node) PER_NODE="$2"; shift 2 ;;            # training runs per node job, one per GPU (default 4)
    --init) LIT_INIT="$2"; shift 2 ;;                # teacher | random: the student's initialisation (lit/base studies)
    --retries) RETRIES="$2"; shift 2 ;;              # attempts per job (afternotok chain; default 3)
    --lmms-tasks) LMMS_TASKS="$2"; shift 2 ;;        # suite benchmarks: lmms-eval task names or sets (six), comma-separated
    --first-seeds) FIRST_SEEDS="$2"; shift 2 ;;      # seeds whose first export gets the suite (default: every seed)
    --allow-recipe-change) ALLOW_RECIPE=1; shift ;;  # train even if a run's overrides differ from its seed-0 run's
    --list) LIST=1; DRY=1; shift ;;
    --dry-run|--status) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$ACCOUNT" ] || [ -n "$DRY" ] || { echo "--account <project> is required" >&2; exit 2; }
case "$LIT_INIT" in teacher|random) ;; *) echo "--init teacher | random" >&2; exit 2 ;; esac
[[ "$RETRIES" =~ ^[1-9][0-9]*$ ]] || { echo "--retries <attempts, at least 1>" >&2; exit 2; }
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
export ONBOARD_VLM_CODE="$CODE"
JOB="$CODE/scripts/slurm/run.sbatch"
OUT="$ONBOARD_VLM_OUT"
ME="${USER:-$(id -un)}"
if [ -z "${CONDA_BASE:-}" ] && [ -n "${CONDA_EXE:-}" ]; then CONDA_BASE="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)"; fi
export CONDA_BASE="${CONDA_BASE:-$ONBOARD_VLM_ROOT/miniforge3}" ONBOARD_VLM_ENV="${ONBOARD_VLM_ENV:-onboardvlm}"
# the launcher's own Python (dry runs, task sets, the recipe guard): the env's, else python3 on PATH, checked once
PY="$CONDA_BASE/envs/$ONBOARD_VLM_ENV/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
if [ -z "$PY" ] || ! PYTHONPATH="$CODE" "$PY" -c "import sys; assert sys.version_info >= (3, 9); import onboard_vlm.eval.suites" 2>/dev/null; then
  echo "no usable Python: neither $CONDA_BASE/envs/$ONBOARD_VLM_ENV/bin/python nor python3 >= 3.9 (conda activate onboardvlm)" >&2; exit 2
fi

cfg_of() { case "$1" in gemma4_*) echo "$1" ;; *) echo "gemma4_$1" ;; esac; }   # e4b -> gemma4_e4b
key_of() { case "$1" in gemma4_e2b) echo e2b_it ;; gemma4_e4b) echo e4b_it ;; *) echo "${1#gemma4_}" ;; esac; }   # = teacher.key
vlm_of() { case "$1" in gemma4_e4b|gemma4_e4b_base) echo google/gemma-4-E4B-it ;; *) echo google/gemma-4-E2B-it ;; esac; }
TEACHER_CFG="$(cfg_of "$TEACHER_CFG")"

# configurations: "<run name>|<hydra overrides>"; the name is the experiment_name the overrides produce (tests check it)
mdo() { case "$1" in *md*) echo "_w${2:-$MD_SCALE}|md.scale=${2:-$MD_SCALE}" ;; *) echo "|" ;; esac; }   # MD scale: name tag | override
shrink() {  # shrink <layers> <width> <init> <layer_selection> <width_selection>   (env: T, IN, OBJ, LR)
  local t="${T:-$TEACHER_CFG}" in="${IN:-$LIT_INPUT}" obj="${OBJ:-$LIT_OBJECTIVE}" lr="${LR:-$LIT_LR}" m; m="$(mdo "${OBJ:-$LIT_OBJECTIVE}")"
  echo "shrink_$(key_of "$t")_${in}_${obj}${m%%|*}_lr${lr}_L$1_D$2_$3_$4-$5|+experiment=shrink/base teacher=$t input=$in objective=$obj task.optimizer.lr=$lr student.num_hidden_layers=$1 student.hidden_size=$2 student.init=$3 student.layer_selection=$4 student.width_selection=$5 ${m#*|}"
}
lit() {  # lit <objective> <mixup alpha> <layers> <width> <share_every> <share_transform> [md scale]   (env: T, IN, LR)
  local t="${T:-$TEACHER_CFG}" in="${IN:-$LIT_INPUT}" lr="${LR:-$LIT_LR}" m; m="$(mdo "$1" "${7:-}")"
  local n="lit_$(key_of "$t")_${in}_$1${m%%|*}_mx$2_lr${lr}_L$3_D$4_x$5-$6" o="" mo="${m#*|}"
  # random init: lit/base's experiment_name has no init field, so the name (and run_id) is set explicitly
  if [ "$LIT_INIT" = random ]; then n+="-random"; o=" student.init=random experiment_name=$n"; fi
  echo "$n|+experiment=lit/base teacher=$t input=$in objective=$1 data_module.collator.mixup_alpha=$2 task.optimizer.lr=$lr student.num_hidden_layers=$3 student.hidden_size=$4 student.share_every=$5 student.share_transform=$6${mo:+ $mo}$o"
}
names() { local n=""; for i in "$@"; do n+="${CONFIGS[$i]%%|*} "; done; echo "${n% }"; }
read -r SL SD <<< "$LIT_STUDENT"
O="$LIT_OBJECTIVE"
PLOTS=()  # "<plot dir>|<label>|<order>|<run names...>"
case "$STUDY" in
  references) CONFIGS=() ;;
  identity) CONFIGS=("$(lit "$O" 0.0 16 768 1 none)") ;;
  lr) CONFIGS=(); for v in 0.0001 0.0003 0.001; do CONFIGS+=("$(LR=$v lit "$O" 0.0 "$SL" "$SD" 1 none)"); done
    PLOTS=("lr|lr {lr}|lr|$(names 0 1 2)") ;;
  target)
    CONFIGS=("$(T=gemma4_e2b lit mseV 0.0 "$SL" "$SD" 1 none)" "$(T=gemma4_e2b lit mse 0.0 "$SL" "$SD" 1 none)"
             "$(T=gemma4_e4b lit mse 0.0 "$SL" "$SD" 1 none)")
    EVAL_VLMS="${EVAL_VLMS:-e2b,e4b}"
    PLOTS=("target|{teacher} {obj}||$(names 0 1 2)") ;;
  input) CONFIGS=(); for v in full280 full aspect crop; do CONFIGS+=("$(IN=$v lit "$O" 0.0 "$SL" "$SD" 1 none)"); done
    PLOTS=("input|{inp}||$(names 0 1 2 3)") ;;
  objective)
    CONFIGS=("$(lit mse 0.0 "$SL" "$SD" 1 none)" "$(lit fm 0.0 "$SL" "$SD" 1 none)" "$(lit md 0.0 "$SL" "$SD" 1 none)"
             "$(lit fm_md 0.0 "$SL" "$SD" 1 none)" "$(lit fm_fmL 0.0 "$SL" "$SD" 1 none)" "$(lit fm_mdL 0.0 "$SL" "$SD" 1 none)")
    PLOTS=("objective_outputs|{obj}||$(names 0 1 2 3)" "objective_layers|{obj}||$(names 1 4 5)") ;;
  md_scale)
    CONFIGS=(); for W in 1.0 10.0 100.0 1000.0; do CONFIGS+=("$(lit fm_md 0.0 "$SL" "$SD" 1 none "$W")"); done
    PLOTS=("md_scale|MD x {w}|w|$(names 0 1 2 3)") ;;
  mixup) CONFIGS=("$(lit "$O" 0.0 "$SL" "$SD" 1 none)" "$(lit "$O" 1.0 "$SL" "$SD" 1 none)")
    PLOTS=("mixup|mixup alpha {mx}||$(names 0 1)") ;;
  multiplex)
    CONFIGS=("$(lit "$O" 0.0 8 "$SD" 1 none)" "$(lit "$O" 0.0 16 "$SD" 2 none)" "$(lit "$O" 0.0 16 "$SD" 2 linear)"
             "$(lit "$O" 0.0 16 "$SD" 2 dwconv)" "$(lit "$O" 0.0 8 "$SD" 2 linear)" "$(lit "$O" 0.0 4 "$SD" 1 none)")
    PLOTS=("multiplex_same_weights|{L} layers, shared x{k} ({tr})||$(names 0 1 2 3)"
           "multiplex_same_depth|{L} layers, shared x{k} ({tr})||$(names 0 4 5)") ;;
  grid)  # the size grid: every (layers, width) of --depths x --widths, from the teacher, with the current recipe
    CONFIGS=(); for D in $WIDTHS; do for L in $DEPTHS; do CONFIGS+=("$(lit "$O" 0.0 "$L" "$D" 1 none)"); done; done
    PLOTS=("grid|L{L} D{D}||$(names $(seq 0 $((${#CONFIGS[@]} - 1))))")
    i=0; for D in $WIDTHS; do  # one row of the grid per width: training curves, ordered by depth
      idx=(); for L in $DEPTHS; do idx+=("$i"); i=$((i + 1)); done
      PLOTS+=("grid_width_$D|{L} layers|L|$(names "${idx[@]}")")
    done ;;
  depth) CONFIGS=(); for L in $DEPTHS; do CONFIGS+=("$(lit "$O" 0.0 "$L" "${SD}" 1 none)"); done ;;
  width) CONFIGS=(); for D in $WIDTHS; do CONFIGS+=("$(lit "$O" 0.0 "$SL" "$D" 1 none)"); done ;;
  init) CONFIGS=("$(shrink 8 384 teacher uniform uniform)" "$(shrink 8 384 teacher first first)" "$(shrink 8 384 random uniform uniform)") ;;
  checks) CONFIGS=() ;;
  *) echo "--study references | checks | identity | lr | target | input | objective | md_scale | mixup | multiplex | depth | width | init | grid" >&2; exit 2 ;;
esac
IFS=, read -r -a GLOBS <<< "$ONLY"  # patterns, not expanded against files
KEPT=(); for c in "${CONFIGS[@]}"; do for g in "${GLOBS[@]}"; do if [[ "${c%%|*}" == $g ]]; then KEPT+=("$c"); break; fi; done; done
CONFIGS=("${KEPT[@]}")
if [ -n "$LIST" ]; then [ ${#CONFIGS[@]} -eq 0 ] || printf '%s\n' "${CONFIGS[@]}"; exit 0; fi

# jobs already in the queue: job name -> the ids of its queued / running jobs (a chain's attempts share the name)
declare -A QUEUED
if command -v squeue >/dev/null 2>&1; then
  while read -r jid jname; do QUEUED[$jname]="${QUEUED[$jname]:+${QUEUED[$jname]}:}$jid"; done < <(squeue -u "$ME" -h -o '%i %j' 2>/dev/null || true)
fi
chain() {  # chain <job-name> <time> <job ids to wait for (afterany), or ""> <batch script> <args...>: prints the attempts' ids
  local name="$1" time="$2" dep="$3" ids="" id k d; shift 3
  for ((k = 1; k <= RETRIES; k++)); do  # attempt k runs only if attempts 1 .. k-1 all ended without success
    if [ "$k" -eq 1 ]; then d="${dep:+afterany:$dep}"; else d="afternotok:$ids"; fi
    id=$(sbatch --parsable --account="$ACCOUNT" --time="$time" --job-name="$name" --output="$SLURM_LOG_DIR/%x-%j.out" \
      --kill-on-invalid-dep=yes ${d:+--dependency=$d} "$@") || { echo "  FAILED   sbatch of $name (attempt $k): run this again later" >&2; return 1; }
    ids="${ids:+$ids:}${id%%;*}"
  done
  echo "  submit   $name -> jobs $ids${dep:+ after $dep}" >&2
  echo "$ids"
}
sub() {  # sub <job-name> <time> <job ids to wait for, or ""> <args for run.sbatch...>; prints the job ids
  local name="$1" time="$2" dep="$3"; shift 3
  if [ -n "${QUEUED[$name]:-}" ]; then echo "  queued   $name (jobs ${QUEUED[$name]})" >&2; echo "${QUEUED[$name]}"; return; fi
  if [ -n "$DRY" ]; then echo "  submit   $name ($time, $RETRIES attempts)${dep:+ after $dep}: $*" >&2; echo "<$name>"; return; fi
  chain "$name" "$time" "$dep" "$JOB" "$@"
}
evals_left() {  # evals_left <trajectory_eval.py args...>: "<run dir> <evaluations still to run>" per run it would evaluate
  "$PY" "$CODE/scripts/trajectory_eval.py" "$@" --lmms_python dry --dry_run 2>/dev/null \
    | sed -n 's/^\[trajectory_eval\] \(.*\): \([0-9][0-9]*\) evaluations to run (.*$/\1 \2/p' || true
}
missing_tasks() {  # missing_tasks <lmms-eval output dir> <tasks, comma-separated>: the tasks without a result there
  "$PY" - "$1" "$2" <<'PY'
import glob, json, os, sys
have = set()
for p in glob.glob(os.path.join(sys.argv[1], "**", "*_results.json"), recursive=True):
    try:
        have.update(json.load(open(p)).get("results", {}))
    except Exception:
        pass
print(",".join(t for t in sys.argv[2].split(",") if t not in have))
PY
}
tdir() { echo "$OUT/trajectories/_teacher_${1#gemma4_}"; }
PACK_DIR="${SLURM_LOG_DIR:-$OUT/slurm}/packs"

if [ "$STUDY" = checks ]; then  # constant answers and lmms-eval's own Gemma 4: what check_study.py compares with
  TASKS="$("$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); from onboard_vlm.eval.suites import task_list; print(','.join(task_list(sys.argv[2])))" "$CODE" "${LMMS_TASKS:-six}")"
  echo "study 'checks' on $TASKS (${DRY:+dry run, }outputs in $OUT/lmms_eval)" >&2
  D="$OUT/lmms_eval/dummy"
  for spec in "yes:pope,vizwiz_vqa_val,textvqa_val,chartqa" "no:pope,vizwiz_vqa_val,textvqa_val,chartqa" "unanswerable:vizwiz_vqa_val" \
              "A:cv_bench_2d,cv_bench_3d" "B:cv_bench_2d,cv_bench_3d" "C:cv_bench_2d" "D:cv_bench_2d"; do
    r="${spec%%:*}"; want=""
    IFS=, read -r -a ts <<< "${spec#*:}"
    for t in "${ts[@]}"; do case ",$TASKS," in *",$t,"*) want="${want:+$want,}$t" ;; esac; done
    [ -n "$want" ] || continue
    left="$(missing_tasks "$D/$r" "$want")"
    if [ -z "$left" ]; then echo "  done     always '$r' ($want)" >&2; continue; fi
    # one process: lmms-eval's dummy model does not split the questions over processes
    ONBOARD_VLM_ENV=onboardvlm-lmms ONBOARD_LMMS_PROCESSES=1 sub "ovlm-dummy-$r" 01:00:00 "" run_lmms_eval.py --model dummy \
      --model_args "response=$r" --tasks "$left" --batch_size 1 --log_samples --output_path "$D/$r" >/dev/null
  done
  C="$OUT/lmms_eval/control_full/gemma4"
  left="$(missing_tasks "$C" "$TASKS")"
  if [ -z "$left" ]; then
    echo "  done     lmms-eval's gemma4 on every question ($C)" >&2
  else  # lmms-eval's loader takes no revision: the pinned snapshot of the teacher's checkpoint, by path
    if [ -n "$DRY" ]; then P="<pinned google/gemma-4-E2B-it snapshot>"; else
      P="$(PYTHONPATH="$CODE" "$PY" -c "from huggingface_hub import snapshot_download; from onboard_vlm.teachers.gemma4 import resolve_revision as r; m = 'google/gemma-4-E2B-it'; print(snapshot_download(m, revision=r(m, None)))")"
    fi
    ONBOARD_VLM_ENV=onboardvlm-lmms sub ovlm-control-gemma4 04:00:00 "" run_lmms_eval.py --model gemma4 \
      --model_args "pretrained=$P,max_soft_tokens=280" --tasks "$left" --batch_size 1 --log_samples --output_path "$C" >/dev/null
  fi
  echo "when these have finished: python scripts/check_study.py" >&2
  exit 0
fi

# VLMs everything is evaluated in: the run teachers' own, plus --eval-vlms
declare -A VLMS
VLMS[$TEACHER_CFG]=1
for c in "${CONFIGS[@]}"; do for o in ${c#*|}; do case "$o" in teacher=*) VLMS[${o#teacher=}]=1 ;; esac; done; done
for v in ${EVAL_VLMS//,/ }; do VLMS[$(cfg_of "$v")]=1; done
echo "study '$STUDY'${CONFIGS:+ (init: $LIT_INIT)}: ${#CONFIGS[@]} configurations x seeds {$SEEDS}, evaluated in ${!VLMS[*]} (${DRY:+dry run, }outputs in $OUT)" >&2

# runs and evaluations inside queued / running jobs (their spec files list them)
declare -A TRAIN_JOB PACKED EVQ
for jname in "${!QUEUED[@]}"; do
  [ -f "$PACK_DIR/$jname.txt" ] || continue
  case "$jname" in
    ovlm-pack-*) while read -r r _; do [ -n "$r" ] && PACKED[$r]="${QUEUED[$jname]}"; done < "$PACK_DIR/$jname.txt" ;;
    ovlm-eval-*) while read -r r v _; do [ -n "$r" ] && EVQ["$r|$v"]="${QUEUED[$jname]}"; done < "$PACK_DIR/$jname.txt" ;;
  esac
done
cost_of() {  # relative cost of a run from its name (ms per step on one GH200: teacher ~260 + ~97 per 768-wide layer)
  if [[ "$1" =~ _L([0-9]+)_D([0-9]+)_ ]]; then echo $(( 2600 + BASH_REMATCH[1] * BASH_REMATCH[2] * 970 / 768 )); else echo 99999; fi
}
# training: every run on one GPU, up to $PER_NODE runs per node job (run_pack.sbatch), longest runs packed together
TODO=() RECIPES=() N_TRAINED=0 N_TQUEUED=0 N_RESUME=0
for c in "${CONFIGS[@]}"; do
  NAME="${c%%|*}"; read -r -a OVR <<< "${c#*|}"
  for s in ${SEEDS//,/ }; do
    RUN="${NAME}_s${s}"
    if [ -f "$OUT/students/$RUN/student.safetensors" ]; then
      echo "  done     $RUN (trained)" >&2; TRAIN_JOB[$RUN]=""; N_TRAINED=$((N_TRAINED + 1))
    elif [ -n "${PACKED[$RUN]:-}" ]; then
      echo "  queued   $RUN (pack jobs ${PACKED[$RUN]})" >&2; TRAIN_JOB[$RUN]="${PACKED[$RUN]}"; N_TQUEUED=$((N_TQUEUED + 1))
    elif [ -n "${QUEUED[$RUN]:-}" ]; then
      echo "  queued   $RUN (jobs ${QUEUED[$RUN]})" >&2; TRAIN_JOB[$RUN]="${QUEUED[$RUN]}"; N_TQUEUED=$((N_TQUEUED + 1))
    else
      CK="$(ls -t "$OUT/checkpoints/$RUN"/*.ckpt 2>/dev/null | head -1 || true)"
      if [ -n "$CK" ]; then echo "  train    $RUN (resumes from $(basename "$CK"))" >&2; N_RESUME=$((N_RESUME + 1)); else echo "  train    $RUN (new)" >&2; fi
      TODO+=("$(cost_of "$NAME")|$RUN|run_distill.py ${OVR[*]} seed=$s ${EXTRA[*]:-}")
      REF="${NAME%-random}_s0"; RF="$OUT/hydra/distill/$REF/.hydra/overrides.yaml"
      if [ "$REF" != "$RUN" ]; then
        if [ -f "$RF" ]; then RECIPES+=("$RUN|$REF|$RF|${OVR[*]} seed=$s ${EXTRA[*]:-}")
        else echo "  note     $RUN: $REF has no saved overrides ($RF) to compare the recipe with" >&2; fi
      fi
    fi
  done
done
# the recipe of every new run is its seed-0 teacher-initialised run's, but for seed / init / name
RECIPE_PY=$(cat <<'PY'
import sys
IGNORED = {"seed", "student.init", "experiment_name", "resume_ckpt", "validate_at_start"}
def overrides(path):
    try:
        import yaml
        return [str(x) for x in (yaml.safe_load(open(path)) or [])]
    except ImportError:  # Hydra writes a plain YAML list of strings
        return [ln[2:].strip() for ln in open(path) if ln.startswith("- ")]
def recipe(items):
    return {k: v for k, _, v in (o.partition("=") for o in items) if k.lstrip("+~") not in IGNORED}
bad = 0
for line in sys.stdin:
    run, ref, path, new = line.rstrip("\n").split("|", 3)
    a, b = recipe(overrides(path)), recipe(new.split())
    if a != b:
        bad += 1
        diff = "; ".join(f"{k}: {a.get(k, '<unset>')} -> {b.get(k, '<unset>')}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k))
        print(f"  RECIPE   {run} differs from {ref}: {diff}", file=sys.stderr)
sys.exit(1 if bad else 0)
PY
)
if [ ${#RECIPES[@]} -gt 0 ] && ! printf '%s\n' "${RECIPES[@]}" | "$PY" -c "$RECIPE_PY"; then
  if [ -n "$DRY" ] || [ -n "$ALLOW_RECIPE" ]; then echo "  warning: the RECIPE lines above differ from their seed-0 runs" >&2
  else echo "nothing submitted: the RECIPE lines above differ from their seed-0 runs (fix the overrides after --, or --allow-recipe-change)" >&2; exit 3; fi
fi

for v in "${!VLMS[@]}"; do  # teacher references (and the blind floor of the suite) in every VLM
  TD="$(tdir "$v")"; TA=(--run_dir "$TD" --teacher --teacher_config "$v" --evals "$EVALS")
  [ -z "$LMMS_TASKS" ] || TA+=(--lmms_tasks "$LMMS_TASKS")
  if [ "$(evals_left "${TA[@]}" | awk -v d="$TD" '$1 == d { print $2 }')" = 0 ]; then
    echo "  done     teacher reference ($TD)" >&2
  else
    sub "ovlm-eval-teacher-${v#gemma4_}" "$EVAL_TIME" "" scripts/trajectory_eval.py "${TA[@]}" --gpus 4 >/dev/null
  fi
done
STAMP="$(date +%y%m%d-%H%M%S)-$$"
if [ ${#TODO[@]} -gt 0 ]; then
  mapfile -t TODO < <(printf '%s\n' "${TODO[@]}" | sort -t'|' -k1,1nr)
  [ -n "$DRY" ] || mkdir -p "$PACK_DIR"
  for ((k = 0; k * PER_NODE < ${#TODO[@]}; k++)); do
    PN="ovlm-pack-${STUDY}-${STAMP}-$k"; SPEC="$PACK_DIR/$PN.txt"; members=()
    for ((j = k * PER_NODE; j < (k + 1) * PER_NODE && j < ${#TODO[@]}; j++)); do
      IFS='|' read -r _ RUN CMD <<< "${TODO[$j]}"; members+=("$RUN")
      [ -n "$DRY" ] || echo "$RUN $CMD" >> "$SPEC"
    done
    if [ -n "$DRY" ]; then
      id="<$PN>"; echo "  submit   $PN ($TIME, $RETRIES attempts, ${#members[@]} runs, one per GPU): ${members[*]}" >&2
    else
      id="$(chain "$PN" "$TIME" "" "$CODE/scripts/slurm/run_pack.sbatch" "$SPEC")"
      echo "           runs: ${members[*]} (logs: \$SLURM_LOG_DIR/<run>-<job id>.out)" >&2
    fi
    for r in "${members[@]}"; do TRAIN_JOB[$r]="$id"; done
  done
fi

# evaluation of every run's trajectory, after its training; grouped by (training job, VLM, arguments), $PER_NODE runs per job
declare -A GROUP GROUP_ARGS
patterns=() GKEYS=() N_EDONE=0 N_EQUEUED=0 N_ESUBMIT=0
for c in "${CONFIGS[@]}"; do
  NAME="${c%%|*}"; read -r -a OVR <<< "${c#*|}"
  RT="$TEACHER_CFG"; for o in "${OVR[@]}"; do case "$o" in teacher=*) RT="${o#teacher=}" ;; esac; done
  patterns+=("$NAME")
  for s in ${SEEDS//,/ }; do
    RUN="${NAME}_s${s}"; TR="$OUT/trajectories/$RUN"
    train="${TRAIN_JOB[$RUN]:-}"
    ST="$LMMS_STEPS"  # --first-seeds: the first export only on these seeds
    if [ -n "$FIRST_SEEDS" ] && [[ ",$FIRST_SEEDS," != *",$s,"* ]]; then ST="$(echo ",$ST," | sed 's/,first,/,/g; s/^,//; s/,$//')"; fi
    for v in "${!VLMS[@]}"; do  # in its own VLM: E1 / E2 / E3 / suite; in another: E3 / suite (eval_vlm_<key>/)
      if [ "$v" = "$RT" ]; then EV="$EVALS"; VA=(); OLD="eval-$RUN"
      else EV="$(echo ",$EVALS," | sed 's/,e1,/,/; s/,e2,/,/; s/^,//; s/,$//')"; OLD="eval-${RUN}-in-${v#gemma4_}"
        VA=(--vlm_id "$(vlm_of "$v")" --eval_tag "vlm_$(key_of "$v")"); fi
      [ -n "$ST" ] || EV="$(echo ",$EV," | sed 's/,lmms,/,/; s/^,//; s/,$//')"
      [ -n "$EV" ] || continue
      ARGS=(--teacher_config "$RT" --evals "$EV" --lmms_steps "${ST:-last}" "${VA[@]}")
      [ -z "$LMMS_TASKS" ] || ARGS+=(--lmms_tasks "$LMMS_TASKS")
      q="${EVQ[$RUN|$v]:-${QUEUED[$OLD]:-}}"
      if [ -n "$q" ]; then
        echo "  queued   evaluation of $RUN in $v (jobs $q)" >&2; N_EQUEUED=$((N_EQUEUED + 1)); continue
      fi
      if [ -z "$train" ] && [ -f "$OUT/students/$RUN/student.safetensors" ] \
         && [ "$(evals_left --run_dir "$TR" "${ARGS[@]}" | awk -v d="$TR" '$1 == d { print $2 }')" = 0 ]; then
        echo "  done     evaluation of $RUN in $v" >&2; N_EDONE=$((N_EDONE + 1)); continue
      fi
      key="$train|$v|${ARGS[*]}"
      if [ -z "${GROUP[$key]+x}" ]; then GKEYS+=("$key"); GROUP_ARGS[$key]="$(printf '%q ' "${ARGS[@]}")"; fi
      GROUP[$key]="${GROUP[$key]:-} $RUN"; N_ESUBMIT=$((N_ESUBMIT + 1))
    done
  done
done
g=0
for key in "${GKEYS[@]}"; do
  train="${key%%|*}"; rest="${key#*|}"; v="${rest%%|*}"
  read -r -a RUNS <<< "${GROUP[$key]}"; eval "ARGS=(${GROUP_ARGS[$key]})"
  for ((k = 0; k < ${#RUNS[@]}; k += PER_NODE)); do
    EN="ovlm-eval-${STUDY}-${STAMP}-$g"; g=$((g + 1)); part=("${RUNS[@]:k:PER_NODE}"); dirs=()
    for r in "${part[@]}"; do dirs+=("$OUT/trajectories/$r"); done
    if [ -z "$DRY" ]; then mkdir -p "$PACK_DIR"; for r in "${part[@]}"; do echo "$r $v" >> "$PACK_DIR/$EN.txt"; done; fi
    sub "$EN" "$EVAL_TIME" "$train" scripts/trajectory_eval.py --run_dir "${dirs[@]}" "${ARGS[@]}" --require_trained --gpus 4 >/dev/null
    echo "           evaluates in $v: ${part[*]}" >&2
  done
done
VERB="submitted"; [ -z "$DRY" ] || VERB="to submit"
echo "training: $N_TRAINED trained, $N_TQUEUED queued, ${#TODO[@]} $VERB ($N_RESUME of them resume); evaluation (run x VLM): $N_EDONE done, $N_EQUEUED queued, $N_ESUBMIT $VERB" >&2
[ ${#CONFIGS[@]} -gt 0 ] || exit 0
if [ ${#PLOTS[@]} -eq 0 ]; then
  case "$STUDY" in depth) LAB='{L} layers'; ORD="L" ;; width) LAB='width {D}'; ORD="D" ;;
    init) LAB='{init} ({ls})'; ORD="" ;; grid) LAB='L{L} D{D}'; ORD="" ;; *) LAB='{L} x {D}'; ORD="" ;; esac
  PLOTS=("$STUDY|$LAB|$ORD|${patterns[*]}")
fi
for v in "${!VLMS[@]}"; do
  K="$(key_of "$v")"; TD="$(tdir "$v")"
  echo "plots in $v, once the evaluations have finished (login node):" >&2
  for pl in "${PLOTS[@]}"; do
    IFS='|' read -r PDIR LAB ORD RUNS <<< "$pl"
    echo "  python scripts/plot_study.py --root $OUT --out $OUT/plots/${PDIR}_in_${K} --runs $RUNS --label '$LAB'${ORD:+ --order $ORD} --vlm $K --teacher_dir $TD" >&2
  done
  AGG=""
  for n in "${patterns[@]}"; do
    case "$n" in *_"$K"_*) ED="eval" ;; *) ED="eval_vlm_$K" ;; esac
    for s in ${SEEDS//,/ }; do AGG+=" --lmms $n=\$(ls -d $OUT/trajectories/${n}_s${s}/step_* | tail -1)/$ED/lmms"; done
  done
  echo "general-suite table in $v (seed mean +- std, retention and visual retention vs its teacher):" >&2
  echo "  python scripts/aggregate_results.py --out $OUT/tables/${STUDY}_in_${K} --lmms teacher=$TD/eval/lmms --lmms blind=$TD/eval/lmms_blind$AGG --reference teacher --blind blind" >&2
  echo "general-suite CIs and paired tests vs the teacher (lmms-eval's own scoring; in the onboardvlm-lmms env), per run, e.g.:" >&2
  echo "  conda run -n onboardvlm-lmms python scripts/lmms_stats.py --model teacher=$TD/eval/lmms --model blind=$TD/eval/lmms_blind --model <run>=<step dir>/$ED/lmms --reference teacher --blind blind --out $OUT/tables/<run>_suite" >&2
done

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
#   quant       the teacher's precision (docs/quantization.md), at --sizes (default 16x768,12x512,8x384,4x256), teacher
#               init: floating-point students distilled from the floating-point teacher (the grid's runs, skipped when
#               trained) and from Google's own W8A8 vision tower (--teacher <t>_w8a8, e.g. gemma4_e2b_w8a8). Also: the W8A8
#               teacher's check on corpus val images (scripts/check_quant_teacher.py) and Google's whole on-device model
#               on the benchmarks (the -qat-mobile checkpoint through lmms-eval's Gemma 4 code path, a reference row).
#   ptq_select  post-training quantization (scripts/ptq.py: Brevitas, exported in Google's format; docs/quantization.md)
#               of the floating-point students at --sizes (default as quant; "grid": every --depths x --widths), seed 0,
#               every --formats (default w8a8,w4a8,w2a8,w8,w4,w2) x --methods (default rtn-clip,rtn-pct,mse-pct,
#               gptq-pct,qronos-pct; weight-only formats take the weight part), runs <name>-<format>ptq-<method>: no training, no
#               benchmarks. Each quantizes its source's end-of-training export (the last trajectory export, the model
#               the benchmarks evaluate). Choose a method per format on the corpus val split (ptq.json's val fidelity,
#               reported by check_study.py --study ptq_select), then
#   ptq         the chosen --formats x --methods (required; or one launcher call per format) on every seed, evaluated
#               like any run (Google's executor in exact fp32). Seed 0's PTQ runs are ptq_select's (the same names):
#               only evaluated. --calib-images / --calib-seed: another calibration set (runs ...-c<n> / -cs<seed>: the
#               calibration sensitivity check).
#   qat         quantization-aware distillation from the floating-point student (docs/quantization.md, section 7): the
#               recipe of the floating-point runs, the student's linears fake-quantized by Brevitas from step 0 (weights:
#               absmax per channel at every step; activations: learned scales, calibrated on PTQ's 512 calibration images
#               before step 0), at --sizes (default 12x384,16x384,12x512,16x512) x --formats (default w8a8,w4a8,w2a8,w8,
#               w4,w2), seed 0 by default; runs <name>-<format>qat, evaluated like any run (their exports in Google's
#               format). Independent of PTQ: no export or PTQ method is used. Compare with --study ptq at the same sizes.
#   loop        looped students (docs/looped.md): a block of k distinct layers applied L / k times (share_pattern cycle,
#               norms per layer), at effective sizes --sizes (default 12x384,16x384,12x512,16x512) x blocks --loop-blocks
#               (default 2,4; a block that does not divide L is skipped), runs <name with x<L/k>-none>-loop, with the
#               untied baselines of the same width at depth L (same compute) and at depth k (same weights); seeds 0,1,2.
#   memory      no training: the memory of every vision encoder of --depths x --widths on one GPU (scripts/vision_memory.py:
#               parameters, weight bytes in bf16 and in Google's W8A8 format, peak activation memory at every token
#               budget with sdpa and eager attention) -> $ONBOARD_VLM_OUT/tables/vision_memory.{json,csv,md}
#   zo_lr       distillation without backpropagation (docs/no_backprop.md): MeZO's learning rate (zeroth-order SGD, two
#               forward passes per step, Malladi et al. 2023) over --zo-lrs (default 0.01,0.001,0.0001,0.00001,0.000001),
#               all parameters (<name>-mezo) and RMSNorm scales + output head only (<name>-mezonh), at --sizes (default
#               8x384), one seed, not evaluated on benchmarks: choose on the validation split (scripts/val_summary.py), then
#   zo          at --sizes (default 12x512,8x384,4x256; teacher init): backpropagation (the grid's runs), MeZO and MeZO
#               norms+head at --zo-lr / --zo-lr-nh, and the output head fitted in closed form (ridge, <name>-ridge; one
#               pass over the same 1M images, no optimizer)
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
# Partitions: --partition <p> for training and PTQ jobs, --eval-partition <p> for evaluation and measurement jobs
# (default: --partition; neither given: the batch scripts' "normal"). On "debug" (CSCS Alps: 30-minute jobs, at most 2
# jobs per user, pending or running) a job's time limit is at most 00:30:00 (--time / --ptq-time / --eval-time default
# to it) and --retries defaults to 2: each attempt continues the previous one (training from its last checkpoint, PTQ
# from its last finished export, evaluation from its last finished benchmark), and any single PTQ export or benchmark
# must fit in one attempt. A submission that would put more than 2 jobs on debug (attempts included, with those already
# there) submits nothing (ONBOARD_VLM_DEBUG_MAX_JOBS sets the limit): debug suits one or two small jobs, e.g. one
# student's evaluation. Evaluation jobs on debug run each suite benchmark over all 4 GPUs (trajectory_eval.py
# --lmms_dp; the same scores as on one GPU), ~4x faster per benchmark (POPE: 6-8 minutes, measured; ~4x that on one
# GPU). Many evaluations: scripts/slurm/debug_evals.sh feeds them to debug two at a time, or short jobs on normal nodes
# (e.g. --per-node 1 --eval-time 01:00:00, one student per job). What happened to them: scripts/slurm/eval_status.sh
# (PTQ jobs: scripts/slurm/ptq_status.sh).
#
# --teacher gemma4_e2b | gemma4_e4b: the LM-input space distilled into (in every run name); --eval-vlms e2b,e4b also
# evaluates every student in the other VLM (E3 + general suite, in eval_vlm_<key>/); --only '<glob>' keeps the
# configurations whose run name matches. Re-running is safe: finished runs ($ONBOARD_VLM_OUT/students/<run_id>) and
# finished evaluations are skipped, queued or running jobs of the same name are reused. Overrides after `--` go to
# every training run (e.g. -- allow_missing_sources=true). --list prints "<run name>|<overrides>" per configuration.
set -euo pipefail
ARGS0=("$@")  # as given: the debug pre-flight check runs this script again with --status
[ -n "${ONBOARD_VLM_OUT:-}" ] || source "$(cd "$(dirname "$0")/.." && pwd)/paths.sh" >/dev/null  # the paths, unless already sourced
ACCOUNT="" STUDY="" SEEDS="" TIME="24:00:00" EVAL_TIME="24:00:00" DRY="" LIST="" TEACHER_CFG="gemma4_e2b"
PARTITION="" EVAL_PARTITION="" GIVEN=" "  # GIVEN: the options given (debug defaults apply to the others)
LIT_STUDENT="8 768" LIT_OBJECTIVE="mse" LIT_INPUT="full280" LIT_LR="0.001" MD_SCALE="1.0" LMMS_STEPS="last" EVALS="e1,e2,e3,lmms"
EVAL_VLMS="" ONLY="*" DEPTHS="2 4 8 12 16" WIDTHS="256 384 512 768" PER_NODE=4
LIT_INIT="teacher" RETRIES=3 LMMS_TASKS="" FIRST_SEEDS="" ALLOW_RECIPE="" SIZES=""
PTQ_FORMATS="" PTQ_METHODS="" CALIB_IMAGES=512 CALIB_SEED=0 PTQ_TIME="12:00:00"
ZO_LRS="0.01 0.001 0.0001 0.00001 0.000001" ZO_LR="" ZO_LR_NH="" LOOP_BLOCKS="2 4"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --account) ACCOUNT="$2"; shift 2 ;;
    --study) STUDY="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --time) TIME="$2"; GIVEN+="time "; shift 2 ;;
    --eval-time) EVAL_TIME="$2"; GIVEN+="eval-time "; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;          # Slurm partition of training and PTQ jobs (default: normal); debug: see above
    --eval-partition) EVAL_PARTITION="$2"; shift 2 ;;  # of evaluation and measurement jobs (default: --partition)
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
    --per-node) PER_NODE="$2"; shift 2 ;;            # training runs (PTQ: processes) per node job, one per GPU (default 4)
    --init) LIT_INIT="$2"; shift 2 ;;                # teacher | random: the student's initialisation (lit/base studies)
    --sizes) SIZES="${2//,/ }"; shift 2 ;;           # quant / ptq / qat / loop / zo / zo_lr studies: <layers>x<width>, comma-separated (ptq: or grid)
    --formats) PTQ_FORMATS="$2"; shift 2 ;;          # ptq / qat studies: quantization formats, comma-separated
    --loop-blocks) LOOP_BLOCKS="${2//,/ }"; shift 2 ;;  # loop study: distinct layers k of the looped block, comma-separated (default 2,4)
    --methods) PTQ_METHODS="$2"; shift 2 ;;          # ptq studies: PTQ methods <weights>-<activations>, comma-separated
    --calib-images) CALIB_IMAGES="$2"; shift 2 ;;    # ptq studies: calibration images (default 512)
    --calib-seed) CALIB_SEED="$2"; shift 2 ;;        # ptq studies: seed of the calibration images (default 0)
    --ptq-time) PTQ_TIME="$2"; GIVEN+="ptq-time "; shift 2 ;;  # ptq studies: one time limit for every PTQ job (default: each job's
                                                     # own, from its exports' estimated times: scripts/slurm/ptq_packs.py)
    --zo-lrs) ZO_LRS="${2//,/ }"; shift 2 ;;         # zo_lr study: MeZO learning rates, decimals
    --zo-lr) ZO_LR="$2"; shift 2 ;;                  # zo study: MeZO's learning rate (all parameters), a decimal
    --zo-lr-nh) ZO_LR_NH="$2"; shift 2 ;;            # zo study: MeZO's learning rate (norms + head; default --zo-lr)
    --retries) RETRIES="$2"; GIVEN+="retries "; shift 2 ;;  # attempts per job (afternotok chain; default 3, 12 on debug)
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
EVAL_PARTITION="${EVAL_PARTITION:-$PARTITION}"
DEBUG_TIME="00:30:00"  # the debug partition's time limit
DEBUG_MAX_JOBS="${ONBOARD_VLM_DEBUG_MAX_JOBS:-2}"  # its QOS: at most 2 jobs per user, pending or running (MaxSubmitJobsPerUser)
given() { [[ "$GIVEN" == *" $1 "* ]]; }
if [ "$PARTITION" = debug ]; then given time || TIME="$DEBUG_TIME"; given ptq-time || PTQ_TIME="$DEBUG_TIME"; fi
if [ "$EVAL_PARTITION" = debug ]; then given eval-time || EVAL_TIME="$DEBUG_TIME"; fi
LMMS_DP=(); [ "$EVAL_PARTITION" != debug ] || LMMS_DP=(--lmms_dp)  # debug: each suite benchmark over all 4 GPUs, to fit 30 minutes
if [ "$PARTITION" = debug ] || [ "$EVAL_PARTITION" = debug ]; then given retries || RETRIES=2; fi
case "$LIT_INIT" in teacher|random) ;; *) echo "--init teacher | random" >&2; exit 2 ;; esac
[ -n "$SEEDS" ] || case "$STUDY" in zo_lr|ptq_select|qat) SEEDS="0" ;; *) SEEDS="0,1,2" ;; esac  # selection studies, QAT: one seed
[ -n "$SIZES" ] || case "$STUDY" in zo) SIZES="12x512 8x384 4x256" ;; zo_lr) SIZES="8x384" ;; qat|loop) SIZES="12x384 16x384 12x512 16x512" ;;
  *) SIZES="16x768 12x512 8x384 4x256" ;; esac
for k in $LOOP_BLOCKS; do [[ "$k" =~ ^[1-9][0-9]*$ ]] || { echo "--loop-blocks <distinct layers>,... (got $k)" >&2; exit 2; }; done
if [ "$SIZES" = grid ]; then SIZES=""; for D in $WIDTHS; do for L in $DEPTHS; do SIZES+="${L}x$D "; done; done; fi
for z in $SIZES; do [[ "$z" =~ ^[0-9]+x[0-9]+$ ]] || { echo "--sizes <layers>x<width>,... (got $z)" >&2; exit 2; }; done
for v in $ZO_LRS $ZO_LR $ZO_LR_NH; do [[ "$v" =~ ^[0-9]*\.[0-9]+$ ]] || { echo "MeZO learning rates are decimals, e.g. 0.0001 (got $v)" >&2; exit 2; }; done
[[ "$RETRIES" =~ ^[1-9][0-9]*$ ]] || { echo "--retries <attempts, at least 1>" >&2; exit 2; }
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
export ONBOARD_VLM_CODE="$CODE"
JOB="$CODE/scripts/slurm/run.sbatch"
OUT="$ONBOARD_VLM_OUT"
ME="${USER:-$(id -un)}"
if [ -z "$DRY" ] && { [ "$PARTITION" = debug ] || [ "$EVAL_PARTITION" = debug ]; }; then
  # debug takes at most $DEBUG_MAX_JOBS jobs per user, pending or running: count what this submission would put there
  # (its dry run) and what is there already, and submit nothing if that is more (a chain cut short would be worse)
  NEW="$( (bash "$0" --status "${ARGS0[@]}" 2>&1 >/dev/null || true) | sed -n 's/^  submit   .* on debug, \([0-9][0-9]*\) attempts.*$/\1/p' | awk '{ n += $1 } END { print n + 0 }')"
  HAVE="$( (squeue -u "$ME" -h -o '%i %P' 2>/dev/null || true) | awk '$2 == "debug"' | wc -l)"
  if [ $(( NEW + HAVE )) -gt "$DEBUG_MAX_JOBS" ]; then
    echo "nothing submitted: the debug partition takes at most $DEBUG_MAX_JOBS jobs per user, pending or running, and this needs $NEW" \
      "(attempts included; $HAVE already there). Use normal nodes with short jobs (e.g. evaluations: --eval-partition normal" \
      "--per-node 1 --eval-time 01:00:00), or fewer jobs on debug (--retries, --sizes, --only)" >&2
    exit 4
  fi
fi
if [ -z "${CONDA_BASE:-}" ] && [ -n "${CONDA_EXE:-}" ]; then CONDA_BASE="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)"; fi
export CONDA_BASE="${CONDA_BASE:-$ONBOARD_VLM_ROOT/miniforge3}" ONBOARD_VLM_ENV="${ONBOARD_VLM_ENV:-onboardvlm}"
# the launcher's own Python (dry runs, task sets, the recipe guard): the env's, else python3 on PATH, checked once
PY="$CONDA_BASE/envs/$ONBOARD_VLM_ENV/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
if [ -z "$PY" ] || ! PYTHONPATH="$CODE" "$PY" -c "import sys; assert sys.version_info >= (3, 9); import onboard_vlm.eval.suites" 2>/dev/null; then
  echo "no usable Python: neither $CONDA_BASE/envs/$ONBOARD_VLM_ENV/bin/python nor python3 >= 3.9 (conda activate onboardvlm)" >&2; exit 2
fi

cfg_of() { case "$1" in gemma4_*) echo "$1" ;; *) echo "gemma4_$1" ;; esac; }   # e4b -> gemma4_e4b
key_of() { case "$1" in gemma4_e2b|gemma4_e4b) echo "${1#gemma4_}_it" ;; gemma4_e2b_w8a8|gemma4_e4b_w8a8) echo "${1:7:3}_it_w8a8" ;; *) echo "${1#gemma4_}" ;; esac; }   # = teacher.key
vlm_of() { case "$1" in gemma4_e4b|gemma4_e4b_base|gemma4_e4b_w8a8) echo google/gemma-4-E4B-it ;; *) echo google/gemma-4-E2B-it ;; esac; }
TEACHER_CFG="$(cfg_of "$TEACHER_CFG")"

# configurations: "<run name>|<hydra overrides>"; the name is the experiment_name the overrides produce (tests check it)
mdo() { case "$1" in *md*) echo "_w${2:-$MD_SCALE}|md.scale=${2:-$MD_SCALE}" ;; *) echo "|" ;; esac; }   # MD scale: name tag | override
shrink() {  # shrink <layers> <width> <init> <layer_selection> <width_selection>   (env: T, IN, OBJ, LR)
  local t="${T:-$TEACHER_CFG}" in="${IN:-$LIT_INPUT}" obj="${OBJ:-$LIT_OBJECTIVE}" lr="${LR:-$LIT_LR}" m; m="$(mdo "${OBJ:-$LIT_OBJECTIVE}")"
  echo "shrink_$(key_of "$t")_${in}_${obj}${m%%|*}_lr${lr}_L$1_D$2_$3_$4-$5|+experiment=shrink/base teacher=$t input=$in objective=$obj task.optimizer.lr=$lr student.num_hidden_layers=$1 student.hidden_size=$2 student.init=$3 student.layer_selection=$4 student.width_selection=$5 ${m#*|}"
}
lit() {  # lit <objective> <mixup alpha> <layers> <width> <share_every> <share_transform> [md scale]   (env: T, IN, LR, Z)
  # Z: a variant named by a suffix: mezo | mezonh | ridge (no backpropagation), qat-<format> (QAT from the float student),
  # loop (share_every layers looped: share_pattern cycle)
  local t="${T:-$TEACHER_CFG}" in="${IN:-$LIT_INPUT}" lr="${LR:-$LIT_LR}" z="${Z:-}" m; m="$(mdo "$1" "${7:-}")"
  local n="lit_$(key_of "$t")_${in}_$1${m%%|*}_mx$2_lr${lr}_L$3_D$4_x$5-$6" o="" mo="${m#*|}"
  # random init: lit/base's experiment_name has no such field, so the name (and run_id) is set explicitly
  if [ "$LIT_INIT" = random ]; then n+="-random"; o+=" student.init=random"; fi
  case "$z" in  # without backpropagation (onboard_vlm/distill/zeroth_order.py); Lightning's manual optimization: no clipping
    mezo) n+="-mezo"; o+=" +task.optimizer.method=mezo +task.optimizer.name=sgd trainer.gradient_clip_val=null" ;;
    mezonh) n+="-mezonh"; o+=" +task.optimizer.method=mezo +task.optimizer.name=sgd +task.optimizer.zo_params=norms_head trainer.gradient_clip_val=null" ;;
    ridge) n+="-ridge"; o+=" +task.optimizer.method=ridge_head trainer.gradient_clip_val=null trainer.check_val_every_n_epoch=10 trainer.val_check_interval=1.0 +callbacks.trajectory.fractions=[0.0,1.0]" ;;
    qat-*) n+="-${z#qat-}qat"; o+=" student.quant=${z#qat-} student.qat_from=float" ;;  # onboard_vlm/quant/qat.py
    loop) n+="-loop"; o+=" student.share_pattern=cycle" ;;  # a block of <layers> / <share_every> layers, looped
    "") ;;
    *) echo "lit: unknown variant Z=$z" >&2; return 2 ;;
  esac
  [ -z "$o" ] || o+=" experiment_name=$n"
  echo "$n|+experiment=lit/base teacher=$t input=$in objective=$1 data_module.collator.mixup_alpha=$2 task.optimizer.lr=$lr student.num_hidden_layers=$3 student.hidden_size=$4 student.share_every=$5 student.share_transform=$6${mo:+ $mo}$o"
}
names() { local n=""; for i in "$@"; do n+="${CONFIGS[$i]%%|*} "; done; echo "${n% }"; }
ptq() {  # ptq <configuration>...: the PTQ configurations of these floating-point students (no training), one per format x method:
  # "<name>-<format>ptq-<method>[-c<n>][-cs<seed>]|ptq:<name> teacher=<t> fmt=<format> method=<method>" (names: scripts/ptq.py)
  printf '%s\n' "$@" | PYTHONPATH="$CODE" "$PY" -c '
import re, sys
sys.path.insert(0, sys.argv[1] + "/scripts")
from ptq import ptq_name
from onboard_vlm.quant import get_format
from onboard_vlm.quant.ptq import methods_for
fmts, methods, n, seed = sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5])
plan = [(f, m) for f in fmts for m in methods_for(get_format(f), methods)]
for line in sys.stdin:
    name, ovr = line.rstrip("\n").split("|", 1)
    t = re.search(r"(?:^| )teacher=(\S+)", ovr).group(1)
    for f, m in plan:
        target = ptq_name(name + "_s0", f, m, n, seed)[:-3]
        print(f"{target}|ptq:{name} teacher={t} fmt={f} method={m}")
' "$CODE" "$PTQ_FORMATS" "$PTQ_METHODS" "$CALIB_IMAGES" "$CALIB_SEED"
}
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
  quant)  # floating-point students of the floating-point and of the W8A8 teacher, at --sizes
    [ "$LIT_INIT" = teacher ] || { echo "--study quant: teacher init (no --init)" >&2; exit 2; }
    TQ="${TEACHER_CFG}_w8a8"; [ -f "$CODE/config/teacher/$TQ.yaml" ] || { echo "no W8A8 teacher config/teacher/$TQ.yaml for --teacher $TEACHER_CFG" >&2; exit 2; }
    CONFIGS=()
    for z in $SIZES; do CONFIGS+=("$(lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)" "$(T=$TQ lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)"); done ;;
  ptq|ptq_select)  # PTQ of the floating-point students at --sizes: every --formats x --methods
    [ "$LIT_INIT" = teacher ] || { echo "--study $STUDY: teacher init (no --init)" >&2; exit 2; }
    if [ "$STUDY" = ptq ] && { [ -z "$PTQ_FORMATS" ] || [ -z "$PTQ_METHODS" ]; }; then
      echo "--study ptq needs --formats and --methods: the methods chosen on the val split (--study ptq_select, then check_study.py --study ptq_select)" >&2; exit 2
    fi
    PTQ_FORMATS="${PTQ_FORMATS:-w8a8,w4a8,w2a8,w8,w4,w2}" PTQ_METHODS="${PTQ_METHODS:-rtn-clip,rtn-pct,mse-pct,gptq-pct,qronos-pct}"
    CONFIGS=(); SRC=()
    for z in $SIZES; do SRC+=("$(lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)"); done
    mapfile -t P < <(ptq "${SRC[@]}") || exit 2
    [ ${#P[@]} -gt 0 ] || { echo "--formats $PTQ_FORMATS --methods $PTQ_METHODS: no PTQ configuration (see the error above)" >&2; exit 2; }
    CONFIGS=("${SRC[@]}" "${P[@]}") ;;
  qat)  # quantization-aware distillation from the floating-point student, at --sizes x --formats (onboard_vlm/quant/qat.py)
    [ "$LIT_INIT" = teacher ] || { echo "--study qat: teacher init (no --init)" >&2; exit 2; }
    PTQ_FORMATS="${PTQ_FORMATS:-w8a8,w4a8,w2a8,w8,w4,w2}"
    for f in ${PTQ_FORMATS//,/ }; do case "$f" in w8a8|w4a8|w2a8|w8|w4|w2) ;; *) echo "--formats: w8a8 w4a8 w2a8 w8 w4 w2 (got $f)" >&2; exit 2 ;; esac; done
    CONFIGS=()
    for z in $SIZES; do for f in ${PTQ_FORMATS//,/ }; do CONFIGS+=("$(Z=qat-$f lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)"); done; done
    for z in $SIZES; do  # per size: the QAT runs' training curves beside the floating-point run's (the grid's)
      idx=(); for ((i = 0; i < ${#CONFIGS[@]}; i++)); do [[ "${CONFIGS[$i]%%|*}" == *"_L${z%x*}_D${z#*x}_"* ]] && idx+=("$i"); done
      FP="$(lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)"
      PLOTS+=("qat_$z|{sprec}||${FP%%|*} $(names "${idx[@]}")")
    done ;;
  loop)  # looped students at effective sizes --sizes, blocks of --loop-blocks distinct layers, and their untied baselines
    [ "$LIT_INIT" = teacher ] || { echo "--study loop: teacher init (no --init)" >&2; exit 2; }
    CONFIGS=(); declare -A SEEN=()
    add() { local c="$1"; [ -n "${SEEN[${c%%|*}]:-}" ] || { SEEN[${c%%|*}]=1; CONFIGS+=("$c"); }; }
    for z in $SIZES; do L="${z%x*}"; D="${z#*x}"
      for k in $LOOP_BLOCKS; do
        if [ "$k" -ge "$L" ] || [ $((L % k)) -ne 0 ]; then echo "  skip     $z with a block of $k layers (does not loop to depth $L)" >&2; continue; fi
        add "$(Z=loop lit "$O" 0.0 "$L" "$D" $((L / k)) none)"
        add "$(lit "$O" 0.0 "$k" "$D" 1 none)"   # untied, the same weights (k layers)
      done
      add "$(lit "$O" 0.0 "$L" "$D" 1 none)"      # untied, the same compute (L layers)
    done
    for D in $(for z in $SIZES; do echo "${z#*x}"; done | sort -un); do  # per width: looped students and both baselines
      idx=(); for ((i = 0; i < ${#CONFIGS[@]}; i++)); do [[ "${CONFIGS[$i]%%|*}" == *"_D${D}_"* ]] && idx+=("$i"); done
      PLOTS+=("loop_width_$D|{L} layers{loop}|L|$(names "${idx[@]}")")
    done ;;
  zo_lr)  # MeZO's learning rate, all parameters and norms + head, at --sizes
    [ "$LIT_INIT" = teacher ] || { echo "--study zo_lr: teacher init (no --init)" >&2; exit 2; }
    CONFIGS=()
    for z in $SIZES; do for v in $ZO_LRS; do CONFIGS+=("$(LR=$v Z=mezo lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)" "$(LR=$v Z=mezonh lit "$O" 0.0 "${z%x*}" "${z#*x}" 1 none)"); done; done ;;
  zo)  # backpropagation vs MeZO vs closed-form head, at --sizes
    [ "$LIT_INIT" = teacher ] || { echo "--study zo: teacher init (no --init)" >&2; exit 2; }
    [ -n "$ZO_LR" ] || { echo "--study zo needs --zo-lr <MeZO learning rate> (choose it with --study zo_lr; --zo-lr-nh for norms + head)" >&2; exit 2; }
    CONFIGS=()
    for z in $SIZES; do L="${z%x*}"; D="${z#*x}"
      [ "$D" -lt 768 ] || { echo "--study zo: the ridge head needs a width below 768 (got $z)" >&2; exit 2; }
      CONFIGS+=("$(lit "$O" 0.0 "$L" "$D" 1 none)" "$(LR=$ZO_LR Z=mezo lit "$O" 0.0 "$L" "$D" 1 none)"
                "$(LR=${ZO_LR_NH:-$ZO_LR} Z=mezonh lit "$O" 0.0 "$L" "$D" 1 none)" "$(Z=ridge lit "$O" 0.0 "$L" "$D" 1 none)")
    done ;;
  checks|memory) CONFIGS=() ;;
  *) echo "--study references | checks | memory | zo_lr | zo | identity | lr | target | input | objective | md_scale | mixup | multiplex | depth | width | init | grid | quant | ptq_select | ptq | qat | loop" >&2; exit 2 ;;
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
secs() {  # secs <[D-]HH:MM:SS>: seconds
  local t="$1" d=0 h m s
  if [[ "$t" == *-* ]]; then d="${t%%-*}"; t="${t#*-}"; fi
  IFS=: read -r h m s <<< "$t"
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#${s:-0} ))
}
limit() {  # limit <time> <partition>: the time, at most the debug partition's limit there
  if [ "$2" = debug ] && [ "$(secs "$1")" -gt "$(secs "$DEBUG_TIME")" ]; then echo "$DEBUG_TIME"; else echo "$1"; fi
}
hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }  # hms <seconds>: HH:MM:SS
chain() {  # [PART=<partition>] [GROW=1] chain <job-name> <time> <job ids to wait for (afterany), or ""> <batch script> <args...>: prints
  # the attempts' ids. GROW=1: attempt k gets k x <time> (at most 24 hours, or <time> if longer): for jobs whose work
  # cannot be split at a time limit (a PTQ export is redone whole), so an attempt that ran out of time is not repeated as is
  local name="$1" time="$2" dep="$3" part="${PART:-}" ids="" id k d t base cap; shift 3
  base="$(secs "$time")"; cap=$(( base > 86400 ? base : 86400 ))
  for ((k = 1; k <= RETRIES; k++)); do  # attempt k runs only if attempts 1 .. k-1 all ended without success
    if [ "$k" -eq 1 ]; then d="${dep:+afterany:$dep}"; else d="afternotok:$ids"; fi
    t="$time"; if [ -n "${GROW:-}" ]; then t="$(hms $(( base * k < cap ? base * k : cap )))"; fi
    t="$(limit "$t" "$part")"
    id=$(sbatch --parsable --account="$ACCOUNT" ${part:+--partition=$part} --time="$t" --job-name="$name" --output="$SLURM_LOG_DIR/%x-%j.out" \
      --kill-on-invalid-dep=yes ${d:+--dependency=$d} "$@") || { echo "  FAILED   sbatch of $name (attempt $k): run this again later" >&2; return 1; }
    ids="${ids:+$ids:}${id%%;*}"
  done
  echo "  submit   $name -> jobs $ids${dep:+ after $dep}" >&2
  echo "$ids"
}
sub() {  # sub <job-name> <time> <job ids to wait for, or ""> <args for run.sbatch...>: an evaluation or measurement job; prints the job ids
  local name="$1" time="$(limit "$2" "$EVAL_PARTITION")" dep="$3"; shift 3
  if [ -n "${QUEUED[$name]:-}" ]; then echo "  queued   $name (jobs ${QUEUED[$name]})" >&2; echo "${QUEUED[$name]}"; return; fi
  if [ -n "$DRY" ]; then echo "  submit   $name ($time${EVAL_PARTITION:+ on $EVAL_PARTITION}, $RETRIES attempts)${dep:+ after $dep}: $*" >&2; echo "<$name>"; return; fi
  PART="$EVAL_PARTITION" chain "$name" "$time" "$dep" "$JOB" "$@"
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
nofirst() { echo ",$1," | sed 's/,first,/,/g; s/^,//; s/,$//'; }   # an --lmms-steps list without "first"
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
if [ "$STUDY" = memory ]; then  # one job on one GPU; the architecture only (no checkpoint but the config)
  M="$OUT/tables/vision_memory"
  echo "study 'memory': {${DEPTHS// /,}} x {${WIDTHS// /,}} (${DRY:+dry run, }outputs in $M.{json,csv,md})" >&2
  if [ -f "$M.json" ]; then echo "  done     vision-encoder memory ($M.md; delete $M.json to measure again)" >&2
  else sub ovlm-memory 02:00:00 "" scripts/vision_memory.py --depths "${DEPTHS// /,}" --widths "${WIDTHS// /,}" \
    --model_id "$(vlm_of "$TEACHER_CFG")" --out "$M" >/dev/null; fi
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
    ovlm-ptq-*) [ ! -f "$PACK_DIR/$jname.runs" ] || while read -r r; do [ -n "$r" ] && PACKED[$r]="${QUEUED[$jname]}"; done < "$PACK_DIR/$jname.runs" ;;
    ovlm-eval-*) while read -r r v _; do [ -n "$r" ] && EVQ["$r|$v"]="${QUEUED[$jname]}"; done < "$PACK_DIR/$jname.txt" ;;
  esac
done
cost_of() {  # relative cost of a run from its name (ms per step on one GH200: teacher ~260 + ~97 per 768-wide layer)
  if [[ "$1" =~ _L([0-9]+)_D([0-9]+)_ ]]; then echo $(( 2600 + BASH_REMATCH[1] * BASH_REMATCH[2] * 970 / 768 )); else echo 99999; fi
}
# training: every run on one GPU, up to $PER_NODE runs per node job (run_pack.sbatch), longest runs packed together
TODO=() RECIPES=() PTQ=() N_TRAINED=0 N_TQUEUED=0 N_RESUME=0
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
    elif [[ "${OVR[0]}" == ptq:* ]]; then  # no training: quantized after its source run (scripts/ptq.py)
      F="${OVR[2]#fmt=}" M="${OVR[3]#method=}"
      echo "  ptq      $RUN ($F PTQ, $M, of ${OVR[0]#ptq:}_s$s)" >&2; PTQ+=("$RUN|${OVR[0]#ptq:}_s$s|$F:$M")
    else
      CK="$(ls -t "$OUT/checkpoints/$RUN"/*.ckpt 2>/dev/null | head -1 || true)"
      if [ -n "$CK" ]; then echo "  train    $RUN (resumes from $(basename "$CK"))" >&2; N_RESUME=$((N_RESUME + 1)); else echo "  train    $RUN (new)" >&2; fi
      TODO+=("$(cost_of "$NAME")|$RUN|run_distill.py ${OVR[*]} seed=$s ${EXTRA[*]:-}")
      # the reference recipe: the seed-0, teacher-initialised, floating-point run with the floating-point teacher
      REF="${NAME%-random}"; REF="${REF/_it_w8a8_/_it_}"
      IGN=""; [ "${NAME/_it_w8a8_/_it_}" = "$NAME" ] || IGN="teacher"  # the teacher-precision condition
      case "$NAME" in
        *-mezo|*-mezonh|*-ridge)  # without backpropagation: the method, its learning rate and its schedule settings
          REF="$(echo "${REF%-*}" | sed -E "s/_lr[0-9.]+_L/_lr${LIT_LR}_L/")"
          IGN="task.optimizer.method,task.optimizer.name,task.optimizer.zo_params,task.optimizer.lr,trainer.gradient_clip_val,trainer.check_val_every_n_epoch,trainer.val_check_interval,callbacks.trajectory.fractions" ;;
        *qat)  # QAT from float: the floating-point run of the same size, but for the student's precision
          REF="${REF%-*}"; IGN="student.quant,student.qat_from" ;;
        *-loop)  # looped: the untied run of the same depth and width, but for the sharing
          REF="$(echo "${REF%-loop}" | sed -E 's/_x[0-9]+-none$/_x1-none/')"; IGN="student.share_every,student.share_pattern" ;;
      esac
      REF="${REF}_s0"; RF="$OUT/hydra/distill/$REF/.hydra/overrides.yaml"
      if [ "$REF" != "$RUN" ]; then
        if [ -f "$RF" ]; then RECIPES+=("$RUN|$REF|$RF|$IGN|${OVR[*]} seed=$s ${EXTRA[*]:-}")
        else echo "  note     $RUN: $REF has no saved overrides ($RF) to compare the recipe with" >&2; fi
      fi
    fi
  done
done
# the recipe of every new run is its seed-0 teacher-initialised floating-point run's, but for seed / init / name (and the
# student's precision and the teacher of the quantization conditions)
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
    return {k.lstrip("+~"): v for k, _, v in (o.partition("=") for o in items) if k.lstrip("+~") not in IGNORED}
bad = 0
for line in sys.stdin:
    run, ref, path, ign, new = line.rstrip("\n").split("|", 4)
    a, b = recipe(overrides(path)), recipe(new.split())
    for k in filter(None, ign.split(",")):
        a.pop(k, None), b.pop(k, None)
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
  [ "$STUDY" != ptq_select ] || break  # nothing evaluated on benchmarks
  TD="$(tdir "$v")"; TA=(--run_dir "$TD" --teacher --teacher_config "$v" --evals "$EVALS" "${LMMS_DP[@]}")
  [ -z "$LMMS_TASKS" ] || TA+=(--lmms_tasks "$LMMS_TASKS")
  if [ "$(evals_left "${TA[@]}" | awk -v d="$TD" '$1 == d { print $2 }')" = 0 ]; then
    echo "  done     teacher reference ($TD)" >&2
  else
    sub "ovlm-eval-teacher-${v#gemma4_}" "$EVAL_TIME" "" scripts/trajectory_eval.py "${TA[@]}" --gpus 4 >/dev/null
  fi
done
if [ "$STUDY" = quant ]; then
  # the W8A8 teacher against transformers' own loading of Google's checkpoint, on corpus val images (check_study.py reports it)
  QK="${TEACHER_CFG#gemma4_}"; QC="$OUT/checks/quant_teacher_$QK.json"
  if [ -f "$QC" ] && grep -q '"version": 2' "$QC"; then echo "  done     W8A8 teacher check ($QC)" >&2
  else sub "ovlm-check-quant-$QK" 01:00:00 "" scripts/check_quant_teacher.py --model_id "$(vlm_of "$TEACHER_CFG")" --out "$QC" >/dev/null; fi
  # Google's whole on-device model (W8A8 vision tower, its own embed_vision, quantized language model and processor) through
  # lmms-eval's Gemma 4 code path (onboard_gemma4 vision_quant=google_mobile: transformers' load of the pinned -qat-mobile
  # checkpoint, one mis-shaped tensor restored): what the W8A8 tower scores in the VLM Google built it for (raw_scores.py)
  TASKS="$("$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); from onboard_vlm.eval.suites import task_list; print(','.join(task_list(sys.argv[2])))" "$CODE" "${LMMS_TASKS:-six}")"
  MC="$OUT/lmms_eval/control_full/gemma4_mobile_$QK"; left="$(missing_tasks "$MC" "$TASKS")"
  if [ -z "$left" ]; then echo "  done     Google's on-device model on every question ($MC)" >&2
  else
    ONBOARD_VLM_ENV=onboardvlm-lmms sub "ovlm-control-mobile-$QK" 12:00:00 "" run_lmms_eval.py --model onboard_gemma4 \
      --model_args "pretrained=$(vlm_of "$TEACHER_CFG"),vision_quant=google_mobile,max_soft_tokens=280" --tasks "$left" --batch_size 1 \
      --log_samples --output_path "$MC" >/dev/null
  fi
fi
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
      id="<$PN>"; echo "  submit   $PN ($(limit "$TIME" "$PARTITION")${PARTITION:+ on $PARTITION}, $RETRIES attempts, ${#members[@]} runs, one per GPU): ${members[*]}" >&2
    else
      id="$(PART="$PARTITION" chain "$PN" "$TIME" "" "$CODE/scripts/slurm/run_pack.sbatch" "$SPEC")"
      echo "           runs: ${members[*]} (logs: \$SLURM_LOG_DIR/<run>-<job id>.out)" >&2
    fi
    for r in "${members[@]}"; do TRAIN_JOB[$r]="$id"; done
  done
fi

if [ ${#PTQ[@]} -gt 0 ]; then  # PTQ, after the sources' training: one GPU process per GPTQ / Qronos export, one per source run for
  # its RTN and one for its MSE exports, $PER_NODE per node job, longest first, each job's time limit sized to its longest
  # process (scripts/slurm/ptq_packs.py: the cost model, measured); attempt k of a job gets k x its limit (chain GROW=1)
  PLAN_OUT="$(for p in "${PTQ[@]}"; do IFS='|' read -r r src fm <<< "$p"; echo "$r|$src|$fm|${TRAIN_JOB[$src]:-}"; done \
    | "$PY" "$CODE/scripts/slurm/ptq_packs.py" --per-node "$PER_NODE")" || { echo "scripts/slurm/ptq_packs.py failed" >&2; exit 1; }
  mapfile -t PROCS <<< "$PLAN_OUT"
  NPK=$(( $(printf '%s\n' "${PROCS[@]}" | cut -f1 | sort -n | tail -1) + 1 ))
  for ((k = 0; k < NPK; k++)); do
    PN="ovlm-ptq-${STUDY}-${STAMP}-$k"; lines=() names=() members=() dep="" t="" est=0 one=0
    for ln in "${PROCS[@]}"; do  # <job> <time limit> <estimated seconds> <longest export> <process> <source run> <plan> <ptq runs> <group>
      IFS=$'\t' read -r pk plim psec pmax pname psrc pplan pruns pgroup <<< "$ln"
      [ "$pk" = "$k" ] || continue
      t="$plim"; dep="$pgroup"; [ "$psec" -le "$est" ] || est="$psec"; [ "$pmax" -le "$one" ] || one="$pmax"
      lines+=("$pname scripts/ptq.py --runs $psrc --plan $pplan --calib_images $CALIB_IMAGES --calib_seed $CALIB_SEED")
      names+=("$pname"); IFS=, read -r -a rr <<< "$pruns"; members+=("${rr[@]}")
    done
    if given ptq-time; then t="$PTQ_TIME"; fi
    t="$(limit "$t" "$PARTITION")"
    if [ $(( one + 300 )) -gt "$(secs "$t")" ]; then  # an export is written whole or not at all
      echo "  note     $PN: an export of it is estimated at $(hms "$one"), more than the time limit $t: it would never finish" >&2
    fi
    grow=""; [ "$RETRIES" -le 1 ] || [ "$PARTITION" = debug ] || grow=" (attempt k: k x the limit)"
    desc="$t${PARTITION:+ on $PARTITION}, $RETRIES attempts$grow, ${#names[@]} GPU process(es), longest ~$(hms "$est")"
    if [ -n "$DRY" ]; then
      id="<$PN>"; echo "  submit   $PN ($desc)${dep:+ after $dep}: ${names[*]}" >&2
    else  # afterany: a source that did not train fails its line (and its evaluations find no export)
      mkdir -p "$PACK_DIR"; printf '%s\n' "${lines[@]}" > "$PACK_DIR/$PN.txt"; printf '%s\n' "${members[@]}" > "$PACK_DIR/$PN.runs"
      id="$(GROW=1 PART="$PARTITION" chain "$PN" "$t" "$dep" "$CODE/scripts/slurm/run_pack.sbatch" "$PACK_DIR/$PN.txt")"
      echo "           ($desc)" >&2
    fi
    echo "           quantizes: ${members[*]}" >&2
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
    if [ -n "$FIRST_SEEDS" ] && [[ ",$FIRST_SEEDS," != *",$s,"* ]]; then ST="$(nofirst "$ST")"; fi
    # quant study: step 0 is the same for either teacher (check_study.py checks the files are identical): the grid's;
    # PTQ runs: their exports are the last one(s) of their source's trajectory
    case "$STUDY" in quant|ptq|ptq_select) ST="$(nofirst "$ST")" ;; esac
    # zo / zo_lr: every run of a size starts from the same (teacher-initialised, floating-point) student: the grid's step 0
    case "$STUDY" in zo|zo_lr) ST="$(nofirst "$ST")" ;; esac
    case "$STUDY" in zo_lr|ptq_select) continue ;; esac  # selection runs: chosen on the validation split, never on benchmarks
    for v in "${!VLMS[@]}"; do  # in its own VLM: E1 / E2 / E3 / suite; in another: E3 / suite (eval_vlm_<key>/)
      if [ "$v" != "$RT" ] && [ "$(vlm_of "$v")" = "$(vlm_of "$RT")" ]; then continue; fi  # the same VLM (another teacher precision)
      if [ "$v" = "$RT" ]; then EV="$EVALS"; VA=(); OLD="eval-$RUN"
      else EV="$(echo ",$EVALS," | sed 's/,e1,/,/; s/,e2,/,/; s/^,//; s/,$//')"; OLD="eval-${RUN}-in-${v#gemma4_}"
        VA=(--vlm_id "$(vlm_of "$v")" --eval_tag "vlm_$(key_of "$v")"); fi
      [ -n "$ST" ] || EV="$(echo ",$EV," | sed 's/,lmms,/,/; s/^,//; s/,$//')"
      [ -n "$EV" ] || continue
      ARGS=(--teacher_config "$RT" --evals "$EV" --lmms_steps "${ST:-last}" "${VA[@]}" "${LMMS_DP[@]}")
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
if [ "$STUDY" = zo_lr ]; then
  echo "once trained: python scripts/val_summary.py --runs '*-mezo' '*-mezonh'    (final validation metrics per run; choose the best per variant)" >&2
  exit 0
fi
if [ "$STUDY" = zo ]; then
  echo "once the evaluations have finished (login node): python scripts/check_study.py --study zo --sizes ${SIZES// /,} --seeds $SEEDS --zo-lr $ZO_LR${ZO_LR_NH:+ --zo-lr-nh $ZO_LR_NH}" >&2
  echo "                                                 python scripts/raw_scores.py" >&2
  exit 0
fi
if [ "$STUDY" = quant ]; then  # raw scores of both teachers' students, and the checks
  echo "once the evaluations have finished (login node): python scripts/check_study.py --study quant --sizes ${SIZES// /,} --seeds $SEEDS" >&2
  echo "                                                 python scripts/raw_scores.py" >&2
  exit 0
fi
if [ "$STUDY" = ptq_select ] || [ "$STUDY" = ptq ]; then
  CS=""; [ "$CALIB_IMAGES" = 512 ] || CS+=" --calib-images $CALIB_IMAGES"; [ "$CALIB_SEED" = 0 ] || CS+=" --calib-seed $CALIB_SEED"
  W="the PTQ jobs"; [ "$STUDY" = ptq_select ] || W+=" and the evaluations"
  echo "once $W have finished (login node): python scripts/check_study.py --study $STUDY --sizes ${SIZES// /,} --seeds $SEEDS --formats $PTQ_FORMATS --methods $PTQ_METHODS$CS" >&2
  [ "$STUDY" = ptq_select ] || echo "                                                 python scripts/raw_scores.py" >&2
  exit 0
fi
if [ "$STUDY" = qat ]; then
  echo "once the evaluations have finished (login node): python scripts/check_study.py --study qat --sizes ${SIZES// /,} --seeds $SEEDS --formats $PTQ_FORMATS" >&2
  echo "                                                 python scripts/raw_scores.py   (QAT rows: S = format, Q = QAT; PTQ rows of --study ptq beside them)" >&2
fi
if [ "$STUDY" = loop ]; then
  echo "once the evaluations have finished (login node): python scripts/check_study.py --study loop --sizes ${SIZES// /,} --loop-blocks ${LOOP_BLOCKS// /,} --seeds $SEEDS" >&2
  echo "                                                 python scripts/raw_scores.py   (looped rows: <L>x<D> loop<k>)" >&2
fi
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

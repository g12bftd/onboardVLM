# Shrinking study: what distillation does, size by size, over training time

The first systematic look at the distillation: take Gemma 4's own vision encoder (16 layers x 768, 12 heads,
~167M parameters with its 2 x 10,240 x 768 position table), make it smaller along one axis at a time,
distil it with the recipe the ladder of [methods.md](methods.md) selected (by default the simplest one: whole
images at 280 tokens, one MSE term), and measure everything over training time.

## 1. The student: the teacher, made smaller (`gemma4_shrink`)

* `transformers`' `Gemma4VisionModel`, unchanged, built from a copy of the **teacher's own** `vision_config`.
  Only depth, width, head count and MLP width change; the patch embedder, 2-D RoPE, position table, clipped
  linears, norms, GELU and the pooler are the teacher's.
* At full size with `init: teacher` it is the teacher, weight for weight (tested: max |difference| = 0). This
  run, the **identity anchor**, must start at fidelity 1 and stay there; if it does not, the recipe is
  broken, not the student.
* Initialisation (`student.init`):
  * `teacher`: depth by layer selection (`uniform`: evenly spaced layers, as DistilBERT; `first`; `last`);
    width by weight selection (Xu et al., ICLR 2024), the same residual channels in every tensor, whole heads
    and MLP units. The output head puts the kept channels back at their teacher positions (x sqrt(768 / width),
    undoing the pooler's sqrt(width)).
  * `random`: transformers' initialiser, seeded by `init_seed`.
* `layer_map: auto` (objectives with intermediate layers only): 3 student layers spread over its depth (the last
  included), each against the teacher layer it was initialised from (or at the same relative depth).

## 2. Studies (`scripts/slurm/submit_shrink_study.sh --study ...`)

Every run uses `+experiment=shrink/base`: the same recipe (`--input`, `--objective`, `--lr`; default the simplest:
whole images at 280 tokens, one MSE term in the LM-input space, no mixup), corpus, schedule and compute (10 epochs x
100k = 1M image samples). One factor changes per study. The identity anchor is `--study identity` (the same recipe
at 16 x 768).

| study | configurations | question |
|---|---|---|
| `identity` | 16 x 768, teacher init | is the recipe sound (fidelity stays at 1)? |
| `grid` | {2, 4, 8, 12, 16} x {256, 384, 512, 768} (`--depths`, `--widths`), teacher init; 16 x 768 is `identity` | what each size keeps; depth vs width at equal parameters / compute (`grid_vs_parameters`, `grid_vs_gmacs_280`) |
| `depth` | `--depths` x the width of `--student`, teacher init | one column of the grid |
| `width` | the depth of `--student` x `--widths`, teacher init | one row of the grid |
| `init` | 8 x 384: teacher-uniform, teacher-first, random | does inheriting the teacher's weights matter, and how? |
| `grid --init random` | the grid, randomly initialised (`student.init=random`, runs `..._x1-none-random_s<seed>`) | what distillation alone reaches, without the teacher's weights |
| `checks` | no training: lmms-eval's constant-answer dummy model and its own Gemma 4 on every benchmark of `--lmms-tasks` | what the scores are checked against (`scripts/check_study.py`) |
| `memory` | no training: every encoder of `--depths` x `--widths` on one GPU (`scripts/vision_memory.py`) | parameters, weight bytes (bf16, Google's format with 8 / 4 / 2-bit linears), peak activation memory per token budget (sdpa / eager), in bytes -> `tables/vision_memory.{json,csv,md}`. Measured on PyTorch. The per-operation memory model (no GPU, every precision): `python scripts/memory_table.py` (`docs/memory.md`) |
| `quant` | `--sizes` (16x768, 12x512, 8x384, 4x256) x (fp \| Google's W8A8 teacher), floating-point students | what distilling from the quantized teacher costs ([quantization.md](quantization.md)) |
| `ptq_select`, `ptq` | no training: post-training quantization (Brevitas, Google's format) of the students at `--sizes`, `--formats` (w8a8, w4a8, w2a8, w8, w4, w2) x `--methods`; seed 0 and val fidelity only, then the chosen methods on every seed, evaluated | what 8 / 4 / 2-bit weights and int8 activations cost each size, and which PTQ method to use ([quantization.md](quantization.md)) |
| `zo_lr`, `zo` | MeZO (all parameters / norms + head) and a closed-form ridge head vs backpropagation, at 12x512, 8x384, 4x256 | distillation without backpropagation ([no_backprop.md](no_backprop.md)) |

Run names spell out the teacher whose LM-input space is distilled into, the input recipe, the objective, the learning
rate and the size (`lit_e2b_it_full280_mse_mx0.0_lr0.001_L8_D384_x1-none`; `--teacher gemma4_e4b` gives `lit_e4b_it_...`),
so no two configurations ever share a run directory, and a cell shared by two studies is trained once.

The same launcher runs the literature studies (`--study lr | target | input | objective | md_scale | mixup | multiplex`: function matching,
manifold distillation, intermediate layers, weight multiplexing), described in [methods.md](methods.md).

Run `identity` and the learning-rate check first, then `grid` with one seed per cell (20 runs) and 3 seeds at three
cells to measure the seed variation ([methods.md](methods.md), step 3).

## 3. What is measured, and when

| when | what | where |
|---|---|---|
| step 0 and every half epoch (val split: corpus groups, budgets 70 / 280 / 1120) | LM-space cosine, MSE, relative error; vision-space cosine, MSE, relative error; worst-5% token cosine; CKA; per budget and per group; training losses | `logs/onboard_vlm/<run_id>/metrics.csv` |
| 10 checkpoints at 0, 1, 2, 5, 10, 20, 35, 50, 75, 100% of training (student exports) | E1 fidelity on fixed subsets (500 images per held-out set, budgets 70 / 280 / 1120); E2 ImageNet k-NN and linear probes, NYUv2 depth; E3 with the student grafted into Gemma 4 E2B, rule-based scores, a fixed sample of 500 questions each: TextVQA val, CV-Bench; on the last export, the full general suite (Cambrian-1 protocol, [protocol.md](protocol.md) E3) | `trajectories/<run_id>/step_*/eval/` |
| once | the teacher's E2 / E3 on the same items (reference lines), and the blind control of the general suite | `trajectories/_teacher_e2b/eval/` |

Every curve has a compute axis (images and soft tokens seen), and every checkpoint is evaluated on the same items.

## 4. Randomness

| source | controlled by | in the study |
|---|---|---|
| student initialisation | `init_seed` (gemma4_shrink) | none for teacher init (deterministic), seeded for random init |
| data: sample order, crops, aspect ratios, budgets per batch | `data_seed` | varies with the seed |
| new heads (intermediate-layer projections) | `seed` | varies with the seed |
| GPU kernels (atomic adds in attention backward) | not controllable at speed | present; covered by the seeds |
| evaluation subsets, bootstrap resamples | fixed seeds | identical for every model and checkpoint |

* `init_seed` and `data_seed` default to `seed`. Three seeds per configuration. To split the variance,
  vary one with the other fixed (e.g. `seed=0 init_seed=1,2`); run ids record them (`_s0_i1_d0`).
* Plots show every seed (thin) and the seed mean (bold). Final values are seed mean +- std.
* Comparisons between configurations (`scripts/aggregate_results.py`) resample seeds and items together,
  with Holm correction across sets. The 500-item E3 subsets have a 95% CI of about +-4 points: they show
  trends over training, not final numbers (run the full sets on the final checkpoints).
* The hyperparameters are fixed across sizes, not tuned per size. Before claiming a size trend, check the
  learning rate at the two extremes (e.g. `task.optimizer.lr=5e-4,2e-3` on 2 x 768 and 16 x 768).

## 5. Commands

From the clone, with no setup: the launcher and the scripts below load `scripts/paths.sh` themselves
(unless it was sourced), and the launcher runs its Python in the `onboardvlm` conda env.

```bash
bash scripts/slurm/submit_shrink_study.sh --account <project> --study identity --dry-run -- allow_missing_sources=true
bash scripts/slurm/submit_shrink_study.sh --account <project> --study identity -- allow_missing_sources=true
bash scripts/slurm/submit_shrink_study.sh --account <project> --study depth -- allow_missing_sources=true
```

`allow_missing_sources=true` only while the corpus is preliminary ([preliminary.md](preliminary.md)). The
script prints the plot command; `scripts/plot_study.py` writes PNG, PDF and a CSV table per figure:
`curves_fidelity`, `curves_budgets`, `curves_groups`, `trajectory_e1/e2/e3`, `final_vs_params`,
`grid_<metric>` (grid study) and `fidelity_vs_downstream` (Spearman rho, 95% CI from a bootstrap over runs).

### Seeds, random init and raw scores (one command per step)

Every step is one command, safe to re-run: it submits only what is missing (trained runs, finished evaluations
and queued jobs are skipped), so re-running it after a failure, or to add seeds, never trains or evaluates twice.

```bash
S="bash scripts/slurm/submit_shrink_study.sh --account <project>"
$S --study checks                                     # constant answers + lmms-eval's own Gemma 4 (harness check)
$S --study grid --init teacher --seeds 0,1,2 --evals lmms --lmms-steps first,last --first-seeds 0 --lmms-tasks six -- allow_missing_sources=true
$S --study grid --init random  --seeds 0,1,2 --evals lmms --lmms-steps first,last --lmms-tasks six -- allow_missing_sources=true
$S --study grid --init random  --seeds 0,1,2 --evals lmms --lmms-steps first,last --lmms-tasks six --status -- allow_missing_sources=true
python scripts/check_study.py                         # PASS / FAIL per check, exit 1 on a FAIL
python scripts/raw_scores.py                          # the table; <root>/tables/raw_scores.csv
python scripts/raw_scores.py --models 12x384,16x512 --init teacher --final   # those students' final rows, every precision
```

* **Partitions.** `--partition` (training and PTQ jobs) and `--eval-partition` (evaluations; default `--partition`).
  The default is the batch scripts' `normal`. On `debug` the time limits are at most 30 minutes, `--retries`
  defaults to 2, and evaluation jobs run each suite benchmark over all 4 GPUs (`--lmms_dp`) so that one fits in an
  attempt. Debug takes at most 2 jobs per user, pending or running: a submission that would put more there submits
  nothing. `scripts/slurm/debug_evals.sh` feeds many evaluations to debug, two at a time, from a login node
  (docs/quantization.md, section 9). `scripts/slurm/eval_status.sh` shows what happened to evaluation jobs: state,
  run time, per-benchmark result lines, the errors, and which benchmarks each student has a result for;
  `scripts/slurm/ptq_status.sh` the same for PTQ jobs: per GPU process one line per export written, and which PTQ runs
  are complete.
* **Time limits.** Every job is a chain of `--retries` attempts (default 3): attempt k starts only if attempts
  1..k-1 did not succeed (`--dependency=afternotok`, `--kill-on-invalid-dep=yes`). `run_pack.sbatch` skips
  trained runs (`students/<run>/student.safetensors`) and resumes the others from their newest checkpoint
  (`checkpoints/<run>/*.ckpt`, written at every validation, i.e. every half epoch; `resume_ckpt=...
  validate_at_start=false`). A lock (`$ONBOARD_VLM_OUT/locks/<run>`) keeps two running jobs off one run.
  A resumed run replays the batches of its interrupted half epoch. If a checkpoint is corrupt, delete it: the
  next attempt resumes from the next newest. A PTQ job's limit comes from its exports' estimated times, and attempt k
  gets k times it, because an export cannot be split at a time limit (docs/quantization.md, section 9).
* **Evaluations.** One job per training job, after all of its attempts (`afterany`), with `--require_trained`:
  only finished runs are evaluated, so `last` is always the end of training (the last trajectory export; the final
  export `students/<run>` is the best-val checkpoint, the same weights when the best validation was the last one).
  Finished benchmarks are skipped, so a timed-out evaluation continues where it stopped; one that ran before its
  runs were trained is submitted again by re-running the command. `--first-seeds 0`: step 0 of a teacher-initialised student is the same for every
  seed (deterministic init), so it is evaluated on seed 0 only (`check_study.py` checks the step-0 exports are
  identical). Random-initialised students differ per seed, so every seed's step 0 is evaluated.
* **Same recipe.** Before submitting, every new run's overrides are compared with those of its size's seed-0,
  teacher-initialised run (`hydra/distill/<run>/.hydra/overrides.yaml`). They may differ only in seed,
  `student.init` and `experiment_name`. Otherwise nothing is submitted (`--allow-recipe-change` to train
  anyway). `check_study.py` compares the full saved configurations after training.
* **`--status`** (= `--dry-run`): per run and evaluation, done / queued / to submit (new or resumed), and the
  counts.
* **`check_study.py`**:
  * *harness*: lmms-eval's own Gemma 4 and our wrapper without a student answer every question identically;
  * *identity*: the 16 x 768 student at step 0 answers like the teacher;
  * *step 0*: identical across seeds for teacher init, different for random init;
  * *recipe*: the saved configurations;
  * *complete*: every run trained and every required snapshot scored on full splits;
  * *resumed* and *datasets*: information only.
* **`raw_scores.py`**: one row per size, init, snapshot (step 0 / final) and seed, with a plain mean +- sd per
  group, next to the teacher, lmms-eval's Gemma 4, the blind control and the constant answers. Scores are
  lmms-eval's headline metric per task (0-100); `~` marks a score on fewer questions than the full split. Next to
  the encoder's parameters, three columns come from the memory model (`docs/memory.md`), in the row's precision:
  * the bytes of its weights;
  * `peak`: the peak memory allocated over its operations, DroNet / DORY layer-wise;
  * `resident`: all weights + the activation peak.

  Both peaks are for the worst-case image of 280 tokens (`--memory_budget`), with attention as written
  (`--memory_attention`).

## 6. Reading the results

1. `identity`: LM-space cosine 1.000 at step 0, and still ~1 at the end. A drop means the objective or
   optimiser moves a perfect student: fix the recipe before anything else.
2. Step 0 of `depth` / `width` (teacher init): how much the inherited network keeps before any training.
3. The curves: how fast each size closes the gap and where it plateaus; per budget (does 1,120 lag?) and per
   group (text-rich vs web).
4. `final_vs_params`: depth vs width at equal parameters; E2 / E3 against the teacher's dashed line.
5. `fidelity_vs_downstream`: whether LM-space fidelity predicts downstream accuracy, which decides whether
   E1 can stand in for E3 when selecting students.

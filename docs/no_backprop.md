# Distillation without backpropagation: MeZO and a closed-form head

Two starting points, both run with the grid's recipe (same teacher, data stream, 1M images and schedule) and
compared with backpropagation at the same sizes (`submit_shrink_study.sh --study zo_lr`, then `--study zo`). Code:
`onboard_vlm/distill/zeroth_order.py` and `task.optimizer.method`.

## 1. Methods

**MeZO** (Malladi et al., "Fine-Tuning Language Models with Just Forward Passes", NeurIPS 2023; SPSA, Spall 1992).
This is the standard starting point: memory equal to inference, and an unbiased estimate of the gradient of the
loss smoothed at scale ε.

- **Two passes per step, no backward.** Every step draws one direction z ~ N(0, I) over the trained parameters. It
  evaluates the loss at θ + εz and θ − εz on the same batch, with the teacher's targets computed once.
- **Update.** It steps θ ← θ − lr · g · z, with g = (L₊ − L₋) / 2ε and ε = 1e-3.
- **Nothing stored.** z is regenerated from (seed, step), so it is never stored. It is identical on every rank and
  after a resume.
- **Optimizer.** The estimate is written into `.grad` and plain SGD steps, which is exactly MeZO.
- **Schedule.** Warmup and cosine as in every run.
- **Variants.** The variance of the estimate grows with the number of trained parameters, hence two:
  - `-mezo`: all parameters (`zo_params: all`);
  - `-mezonh`: RMSNorm scales and the output head only (`zo_params: norms_head`).

**Ridge head** (`-ridge`). This is the simplest gradient-free baseline: keep the teacher-derived encoder and fit
only the student's linear output head `head: D → 768` in closed form.

- **Statistics.** One pass over the same stream accumulates XᵀX, XᵀY and YᵀY in fp64. X is the head's inputs and Y
  the teacher's tokens after `embed_vision`'s scale-free RMSNorm, the LM's view of the target. Even and odd steps
  are kept apart.
- **Fit.** The head minimises Σ‖P(Wx − y)‖² + λ‖PW‖², with P the `embed_vision` projection, giving
  W = (XᵀX + λI)⁻¹XᵀY. This is the LM-input-space MSE the `mse` objective measures, up to the RMSNorm of the
  student's own tokens.
- **Regularisation.** λ = α · tr(XᵀX) / D, with α chosen by two-fold cross-validation over 1e-8 … 1. The head is
  then refitted on both halves.
- **Outputs.** The fit, its CV risks and the head's LM-space error before and after go to `ridge_head.json` next to
  the export. The ridge head needs a width below 768, where the head is a linear map.

MeZO and the ridge head both use Lightning's manual optimisation (`trainer.gradient_clip_val=null`, set by the
launcher).

## 2. Protocol

1. **Learning rate on the validation split** (`--study zo_lr`). The grid is 1e-2 … 1e-6 for both variants, at 8x384
   with seed 0. `scripts/val_summary.py` ranks the learning rates by the end-of-training `val/fid_lm_cos`, the
   corpus val split and the weights that get evaluated, and flags a best value at the edge of the grid. Benchmarks
   are never used to choose. These runs are not evaluated on benchmarks.
2. **Comparison** (`--study zo --zo-lr <lr> [--zo-lr-nh <lr>]`). At 12x512, 8x384 and 4x256 with seeds 0–2, the
   study compares backpropagation (the grid's runs, trained once), MeZO, MeZO norms + head, and the ridge head. Every
   method starts from the same teacher-derived student, so step 0 is the grid's and is not re-evaluated.
   `check_study.py --study zo` checks:
   - the learning rates are the validation-best of step 1;
   - step 0 is identical across methods;
   - the recipe differs only in the method's settings;
   - the ridge regularisation lies inside its grid;
   - every run is complete.

## 3. What to expect

- **MeZO needs many more steps than backpropagation.** Its convergence slows with the number of trained parameters
  (Malladi et al. fine-tune with prompts for 100k steps). Here it gets the grid's 30k steps on 2–40M parameters.
  - Expect it to improve on step 0 but stay far from backpropagation.
  - The norms + head variant trades capacity for a lower-variance estimate.
  - The comparison is at equal data and steps. A MeZO step costs two student forward passes and no backward pass,
    against about three forward-equivalents for backpropagation, so it is not equal compute: report images seen
    and GPU hours, which every run logs.
- **The ridge head is a one-pass, optimizer-free lower bound** on what re-mapping the inherited features can do.
  Fidelity above it shows that training the encoder matters.

## 4. Commands

```bash
S="bash scripts/slurm/submit_shrink_study.sh --account <project>"
$S --study zo_lr -- allow_missing_sources=true          # 10 runs, seed 0, 8x384; no benchmark evaluation
python scripts/val_summary.py --runs '*-mezo' '*-mezonh' # prints the --zo-lr / --zo-lr-nh to pass on
$S --study zo --zo-lr <lr> --zo-lr-nh <lr> --seeds 0,1,2 --evals lmms --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study zo --sizes 12x512,8x384,4x256 --seeds 0,1,2 --zo-lr <lr> --zo-lr-nh <lr>
python scripts/raw_scores.py                             # column M: bp / mezo / mezo-nh / ridge
```

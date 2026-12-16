# Quantization: Google's format, Brevitas PTQ / QAT, and the quantized teacher

Code: `onboard_vlm/quant/` (`formats.py`, `brevitas_quant.py`, `google.py`, `exact.py`, `ptq.py`, `qat.py`), `scripts/ptq.py`.
Checks: `scripts/check_quant_teacher.py`, `scripts/check_study.py --study quant | ptq_select | ptq | qat`, `tests/test_quant.py`,
`tests/test_ptq.py`.
Studies (`scripts/slurm/submit_shrink_study.sh`):

- `quant`: the teacher's precision;
- `ptq_select`, then `ptq`: post-training quantization of the students, the method chosen on the val split;
- `qat`: quantization-aware distillation from the floating-point student, the distillation recipe unchanged (section 7).

## 1. How Google quantizes Gemma 4 E2B / E4B

Read off the checkpoints at the pinned revisions (`onboard_vlm/quant/google.py`, `QAT_MOBILE`).

| release | language model | vision tower |
|---|---|---|
| `-qat-q4_0-unquantized`, `-qat-q4_0-gguf` | Q4_0 (QAT) | bf16 (GGUF mmproj BF16) |
| `-qat-w4a16-ct` (compressed-tensors, vLLM) | int4 weights | bf16 (every vision module in `ignore`) |
| `-qat-mobile-transformers` (on-device, "wNa8o8") | 2 / 4 / 8-bit weights, static int8 activations, int8 KV cache | **W8A8** |

**Google's W8A8 vision tower** has this format:

- **What is quantized: the 7 linears of every encoder layer** (q, k, v, o, gate, up, down).
  - Weights are int8, with one symmetric fp32 `weight_scale` per output channel.
  - Activations are static symmetric int8 at the linear's input and output, each with one fp32 scale per tensor
    (`input_activation_scale`, `output_activation_scale`).
- **What stays floating point (bf16 in the checkpoint):** the patch embedder, the position table, every norm, the
  attention matmuls (QK^T and attention x V, no scales stored for them) with their softmax, the residual adds, the
  pooler, and `embed_vision`.
- **The activation scales are Gemma 4's own clip ranges.** The bf16 checkpoint's clipped linears store ranges of
  [-128 s, 127 s]. The rule `s = max(|min| / 128, max / 127)` gives Google's stored scale for all 224 ranges, up to
  the bf16 rounding of the bounds (< 0.5%).
- **The int8 weights are `round(bf16 weight / weight_scale)` of the bf16 release.** This holds for all 150,994,944
  weights, so the vision weights were not retrained. The scales are 1.5–2x the per-channel `max |w| / 127`: they come
  from Google's QAT, not from an absmax rule. The q / k norms are rebalanced, which changes nothing: with int8
  weights and Google's norms the tower equals the bf16 one, cos 1.0000.
- **Size.** 184,374,144 bytes in W8A8 against 334,730,112 in bf16 (`weight_bytes(model, "w8a8")`, tested). E2B and
  E4B share this tower.
- **The mobile `embed_vision` was retrained** (fp32). It differs from the bf16 one: LM cos 0.956 on the same tokens.
- **transformers runs it** with `integrations/gemma_quant.py`. `QuantizedLinear` computes
  `srq(F.linear(srq(x, s_in), q_w * s_w), s_out)`, where `srq(x, s) = clamp(round(x / s), -128, 127) * s`.
  2- and 4-bit weights are packed into uint8 (four / two per byte).

## 2. Formats

`quant: <format>` of a `gemma4_shrink` student (`onboard_vlm/quant/formats.py`):

| format | encoder linears (7 per layer) | their activations | output head (D -> 768, when D < 768) |
|---|---|---|---|
| `w8a8` | int8 per output channel | static int8 in and out, per tensor | int8 weights, int8 input, float output |
| `w4a8` | int4 per output channel (packed 2 / byte) | static int8 in and out | same |
| `w2a8` | int2 per output channel (packed 4 / byte) | static int8 in and out | same |
| `w8` / `w4` / `w2` | as above | floating point (activation scales 0) | int8 weights, float input |

- **Everything else stays as in Google's tower**: floating point, stored in bf16. That covers the patch embedder,
  norms, attention matmuls and softmax, residuals and pooling. The quantized arithmetic is exactly Google's, so the
  W8A8 student is in the format of Google's own W8A8 tower.
- **The head keeps 8-bit weights** at every bit width. It feeds `embed_vision` directly and is one linear, so 8 bits
  cost almost nothing in bytes.
- **The layout is Google's**: transformers' `QuantizedLinear` (`num_bits` 8 / 4 / 2) loads an export as it loads
  Google's checkpoint.
- **Bytes**: the export's exact bytes are `student_stats.json`'s `deployed_bytes`. Every size's weight bytes in every
  format, and the peak memory over every operation, are in `scripts/memory_table.py` (`docs/memory.md`).
- **Weight-only formats** isolate what activation quantization costs: they differ from the floating-point student by
  their weights alone. Their exports store zero activation scales, which transformers treats as "not quantized", and
  keep Gemma 4's float clip (the 4 clip bounds of every linear, bf16): with `a8` the int8 grid replaces the clip, as
  in Google's W8A8 tower (`use_clipped_linears: false`); without it, nothing would, and dropping it would change the
  model beyond its weights.

## 3. Two implementations, one arithmetic, verified

- **Brevitas 0.13.4** (pinned) produces the quantized model: calibration, scales, GPTQ / Qronos, and the
  fake-quantized forward of QAT (`brevitas_quant.py`: `FakeQuantLinear`, a `brevitas.nn.QuantLinear` run in fp32).
  - Its integer arithmetic is Google's: symmetric signed integers, `clamp(round(x / s), lo, hi) * s`.
  - Its 8-bit activation range is -128..127 (non-narrow), as Google's.
- **Google's executor** (transformers' `QuantizedLinear`) runs every quantized model: evaluation, the grafted VLM,
  the W8A8 teacher.
  - An export holds the integers and scales of Brevitas' quantizers, packed in Google's layout (`export_tensors`).
  - Export checks recover the integers from `ints * scale == quant_weight` before packing.
- **Exact fp32** (`exact.py`): every quantized model runs with autocast off, TF32 off (`fp32_precision = "ieee"`) and
  SDPA's math kernel.
  - bf16 or TF32 would change `x / s` before rounding, hence the integer codes. The model would no longer be the one
    deployed.
  - A quantized student keeps its tensors in fp32 under `.to(bf16)`. A cast only sets the dtype it hands its tokens
    over in.
  - The deployed precision of the non-quantized tensors is bf16. PTQ therefore rounds them to bf16 before quantizing
    (`round_float_rest`), so calibration and GPTQ see the deployed model.
- **Verified:**
  - `tests/test_quant.py`: layer by layer, Brevitas' model and the executor loaded from the export give identical
    outputs (max |diff| 0) for every format, weight scale and activation calibration, on CPU, also under bf16
    autocast. Packing round-trips through transformers' own unpackers.
  - Every PTQ export: `scripts/ptq.py` reloads it as evaluation does (`load_student`) and compares the whole model
    with the Brevitas model on 32 calibration images (relative MSE < 1e-6, fraction of identical outputs reported in
    `ptq.json`).
  - On GPU, a different matmul kernel may round a value on a rounding boundary to the neighbouring level, hence a
    tolerance there.
  - `tests/test_ptq.py` runs `scripts/ptq.py` with every method (RTN, MSE, GPTQ, Qronos; W8A8, W4A8, W4) on the CPU,
    and on the GPU where there is one (`docs/setup_cscs.md` runs the suite on a GPU node): the source, the reloaded
    export, the teacher and the images all on the device the jobs use.
  - The W8A8 teacher (section 8) is checked bit-identical to transformers' own load of Google's mobile checkpoint.

## 4. PTQ methods (`onboard_vlm/quant/ptq.py`; method = `<weights>-<activations>`)

**Weights**, per output channel, symmetric:

| `rtn` | absmax scale `max(abs(w)) / (2^(b-1) - 1)` (narrow range), round to nearest. No data. |
|---|---|
| `mse` | the scale minimising the weight MSE over 100 candidates (Brevitas `MSESymmetricScale`), round to nearest. No data. |
| `gptq` | `mse` scales, then GPTQ (Frantar et al. 2023): column-wise rounding with second-order error feedback from the calibration inputs' Hessian. Act-order; layers in order, each seeing the already-quantized layers before it (quantized inputs); q / k / v and gate / up as parallel groups. |
| `qronos` | `mse` scales, then Qronos (Zhang et al. 2025, Brevitas): like GPTQ, but also corrects the error the quantized upstream layers put into its inputs (float targets). The strongest published data-driven rounding in Brevitas. |

**Activations** (formats `a8`), static per tensor, from the calibration images:

| `clip` | Google's rule on the student's clip ranges, `max(abs(lo) / 128, hi / 127)`: exactly how Google's W8A8 scales were set (section 1). No data, except for the head's input, which has no clip range (`pct` there). |
|---|---|
| `pct` | the 99.999th percentile of `abs(x)` per image (Brevitas' default static calibration), averaged over the calibration images. |
| `mse` | the scale minimising the quantization MSE of the activations, per image, averaged over the calibration images. |
| `max` | the max of `abs(x)` per image, averaged over the calibration images (outlier-sensitive). |

- **Calibrated scales are capped at the clip scale.** A Gemma 4 clipped linear clamps its input and output to its
  ranges, so a value beyond the clip range never occurs: a larger scale would only waste levels.
- **Recommended**, to be confirmed by the PTQ study on val:
  - **W8A8**: the activations dominate the error (section 8: Google's own W8A8 tower is far from bf16 because of
    them), so compare `clip` (Google's) with `pct`. `rtn` weights are close to lossless at 8 bits.
  - **W4A8**: `gptq` or `qronos` weights with `pct` activations. RTN at 4 bits loses accuracy in ViTs; GPTQ-type
    rounding recovers most of it.
  - **W2 / W2A8**: no PTQ is expected to hold at 2 bits. Run it as the floor and the starting point of QAT.
  - The defaults of `--study ptq_select` (`rtn-clip, rtn-pct, mse-pct, gptq-pct, qronos-pct`) change one factor at a
    time: activation rule (`rtn-clip` vs `rtn-pct`), weight scales (`rtn-pct` vs `mse-pct`: absmax vs MSE-optimal),
    error-compensating rounding with the same MSE scales (`mse-pct` vs `gptq-pct`), and input-error correction
    (`gptq-pct` vs `qronos-pct`). Weight-only formats take `rtn, mse, gptq, qronos`.

## 5. Calibration and selection data

- **Calibration images** (`calibration_manifest`) come from the corpus training split only, never val or test (which
  select and report) and never benchmark images:
  - drawn per training-mixture component in proportion to its weight (`config/data_module/general_vision.yaml`,
    largest-remainder allocation);
  - uniformly at random within a component, with a fixed seed;
  - inside the student's input domain (aspect ratio <= 4);
  - at the deployment budget, 280 tokens;
  - `--calib_images 512` by default; GPTQ needs far fewer than the ~2,500 patches x 512 images give it;
  - one unpadded image per forward pass, so padding never enters a statistic;
  - the same images for every student, format and method;
  - the split is the runs' own: `corpus_split` from their saved configurations (all runs of one call must agree), and
    their mixture must be the one followed (`--data_config`). `scripts/ptq.py` refuses anything else, so no
    calibration image is in a run's val or test split;
  - runs trained with `allow_missing_sources=true` (preliminary runs on a partly built corpus) trained on the mixture
    without the components not on disk, renormalised over the rest. Calibration and selection images follow that same
    mixture, with the same on-disk test (`onboard_vlm/data/availability.py`). This holds only on the corpus those runs
    read: the corpus manifest's digest of the kept images must equal the one in each run's
    `students/<run>/provenance.json`, so the components missing now are the ones missing in training. All runs of one
    call must agree on `allow_missing_sources`. `ptq.json` records `allow_missing_sources`, the components left out
    and the mixture used;
  - the manifest (component, shard index, sample id, size, budget) and its sha256 are in every `ptq.json`.

  A calibration set that matches the training distribution is the standard (GPTQ, Brevitas' examples). It matters
  more for the activation ranges than for GPTQ. Sensitivity: `--calib-images 128` or `--calib-seed 1` (runs
  `...-c128` / `...-cs1`).
- **Selection** (`val_fidelity`): 256 images of the corpus val split, drawn the same way. They give E1's fidelity
  metrics (`fid_lm_cos`, ...) against the source run's teacher, for the floating-point student (bf16) and every
  quantized export, in `ptq.json`. A method is chosen per format on these, as training selects on val. Test and the
  benchmarks are only reported.

## 6. Exports, run names, files

`scripts/ptq.py` writes `<run>-<format>ptq-<method>[-c<n>][-cs<seed>]_s<seed>`. The method is `<weights>-<activations>`,
or `<weights>` alone for weight-only formats. Example: `lit_e2b_it_..._x1-none-w4a8ptq-gptq-pct_s0`.

- `trajectories/<ptq run>/step_<n>/` is the PTQ of the source's end-of-training export (its last trajectory export;
  `--steps first` / `all` add others). It is evaluated by `trajectory_eval.py` like any run, so the quantized and the
  floating-point rows of the results are the same model: every benchmark of a run is of its end-of-training export.
- `students/<ptq run>/` is a copy of the quantized end of training (`ptq.json`: `same_weights_as`), written last: it
  marks the run done, and `check_study.py` chooses the method on its val fidelity. The source's best-val checkpoint
  (`students/<run>`) is not quantized.

Each export directory holds:

- `student.safetensors`: Google's tensors;
- `student_config.json`: `quant: <format>`;
- `student_stats.json`: `deployed_bytes`, logical parameters;
- `ptq.json`:
  - the source and its sha256;
  - the method and Brevitas' report (scales, calibration, GPTQ / Qronos groups);
  - the calibration and val manifests;
  - the export check;
  - the val fidelity;
  - the device it was made on (`device`, `device_name`: calibration statistics and GPTQ / Qronos round per device);
  - versions of Brevitas / transformers / torch.

## 7. Quantization-aware distillation (QAT)

The student is trained by the distillation recipe of its floating-point run, with its linears fake-quantized in the
format it will be deployed in, so that it learns the function its export computes. Brevitas' QAT layers
(`FakeQuantLinear`, a `brevitas.nn.QuantLinear` in fp32 islands inside bf16-mixed training); straight-through rounding.
Two starting points (`student.qat_from`).

### 7.1 From the floating-point student (`qat_from: float`, `--study qat`)

Independent of PTQ: no export, no GPTQ / MSE scale. The run is the floating-point run of its size, seed and teacher with
two overrides (`--study qat` writes them; the launcher and `check_study.py` check that nothing else differs):

```
student.quant=w4a8 student.qat_from=float      # run name: <floating-point run>-w4a8qat
```

- **Start.** The student is built by its config exactly as the floating-point run's (`init: teacher`: the same
  teacher layers and channels, the same step 0 before quantization). `init_qat_from_float` then replaces the format's
  linears (the 7 of every layer and the head, Google's layout, section 2) by Brevitas QAT layers carrying those weights.
- **Weight scales.** One per output channel, `max |w| / (2^(b-1) - 1)` of the current weights, recomputed at every
  forward (Brevitas `STATS`, narrow range: Google's `[-(2^(b-1)-1), 2^(b-1)-1]` grid). Nothing to learn: the scale follows
  the weights, as PTQ's `rtn` would compute it from them.
- **Activation scales (`a8`).** One per quantized tensor (each linear's input and output; the head's output stays
  floating point), *learned*: a parameter holding `log2` of the range (`RestrictValueType.LOG_FP`, as in Brevitas' QAT
  examples), so a step of the optimiser changes a scale by a factor, whatever its magnitude. The straight-through
  estimator through Brevitas' round and clamp gives them LSQ's gradient (Esser et al., ICLR 2020). They are trained by
  the run's AdamW and schedule, without weight decay (0-d tensors: `base_task.py` decays matrices only).
- **Initialisation of the activation scales.** Before step 0, `run_distill.py` calls `onboard_vlm/quant/qat.py`
  (`prepare_for_training`): the floating-point student, its clip ranges active, runs on `student.quant_calib_images`
  (512) images of the corpus **training** split, and each scale starts at `pct` (the 99.999th percentile of `|x|` per image,
  averaged over the images), capped at the clip scale where there is a clip range. These are the very images
  `scripts/ptq.py` calibrates that run's PTQ exports on: PTQ's calibration manifest (seed 0), drawn from the run's own
  configuration (its training mixture, `allow_missing_sources` included, split definition and training budgets).
  Calibration draws its images outside the training data stream and restores the RNG state, so the QAT run sees the
  floating-point run's batches. Then the int8 grid replaces the float clip ranges (`finalize`, as PTQ): training, every
  validation and every export compute the deployed function.
- **Step 0 = PTQ `rtn-pct`.** With the floating-point rest rounded to bf16 as PTQ rounds it, the QAT student computes at
  step 0 exactly what PTQ's `rtn-pct` (weight-only: `rtn`) model computes; the activation scales agree to 2 ulp (stored as
  `log2`) (`tests/test_quant.py`). Training starts from PTQ's simplest method and learns from there.
- **Report.** `logs/onboard_vlm/<run>/qat_calibration.json`: the images (count, seed, budgets, split, mixture,
  manifest sha256), the scales and how many were capped. `check_study.py --study qat` checks that every QAT run's
  images are PTQ's (the manifest of the PTQ exports of its size calibrated on as many images) and its recipe the
  floating-point run's.
- **Resuming.** A resumed run (`resume_ckpt`, `run_pack.sbatch`) skips the calibration: the trained scales are loaded
  with the checkpoint (`validate_at_start` must be false, which `run_pack.sbatch` sets).
- **End to end.** `tests/test_ptq.py` runs `run_distill.py` with the grid's recipe (`+experiment=lit/base`, offline:
  the tiny teacher on the CPU) and `student.quant=w4a8 student.qat_from=float` on a finalized corpus. It checks that the
  29 scales are calibrated on PTQ's manifest before step 0, that the run trains, and that the step-0 and final exports
  are int4 / int8. It then resumes the run from its last checkpoint and checks that the scales are loaded, not
  recalibrated, and keep learning.
- **Exports.** Every trajectory export and the best checkpoint are written in Google's layout (`save_student` ->
  `export_tensors`): integers and fp32 scales for the quantized linears, everything else in bf16, as every quantized
  export. The export computes exactly what the QAT student computes with its floating-point rest in bf16 (tested; the
  student trains that rest in fp32 / bf16-mixed, as the floating-point students do). They are evaluated like any run
  (E1 and the benchmarks through Google's executor, exact fp32). `raw_scores.py`: rows of their format, Q = `QAT`, beside
  the PTQ rows of the same size.
- **Formats.** `w8a8 w4a8 w2a8 w8 w4 w2` (`--formats`). Weight-only formats have no activation scale: nothing to
  calibrate; their float clip ranges stay (section 2).

### 7.2 From a PTQ export (`qat_from: export`)

```
student.quant=w4a8 student.quant_init=$ONBOARD_VLM_OUT/students/<run>-w4a8ptq-gptq-pct_s0 student.quant_weight_scale=fixed
```

- **Start.** The student is built as usual, then takes the export's weights (`init_qat`). At step 0 it computes
  exactly what the export computes (tested).
- **Scales.** The activation scales stay the export's. The weight scales are `fixed` (the export's) or `dynamic`
  (absmax of the current weights, recomputed every step).
- **Export.** It goes through the same path (`save_student` -> Google's layout).

QAT is the route when PTQ falls short: W2, and probably W4A8 at small widths. Google's own int4 / int2 releases are QAT.

## 8. The quantized teacher and what Google's W8A8 tower does

The quantized teacher (`teacher=gemma4_e2b_w8a8`) is Google's W8A8 vision tower itself, tensor for tensor:

- `load_google_vision_tower` loads every `model.vision_tower.*` tensor of the mobile checkpoint, strictly, into
  transformers' `QuantizedLinear`;
- it runs in exact fp32;
- it is followed by the **bf16** checkpoint's `embed_vision`.

Every condition is evaluated in the same VLM (bf16 E2B with the student grafted in), so only the tower changes.
`check_quant_teacher.py` checks, on corpus val images:

- this tower is **bit-identical** to transformers' own load of Google's whole mobile model (`load_google_mobile_vlm`);
- Google's scale rule reproduces the stored scales;
- the int8 weights are the rounded bf16 ones.

**Loading Google's mobile model with transformers.** transformers 5.23–5.27 cannot load it as published.
`QuantizedEmbedding` creates `embed_tokens_per_layer.embedding_scale` as `[262144, 1]`, while the checkpoint stores
`[262144, 35]` (block-wise, which its dequantization handles). `load_google_mobile_vlm` therefore:

- loads with `ignore_mismatched_sizes`;
- puts that one tensor back;
- fails on any other mismatch.

**The W8A8 tower is far from the bf16 one, in its last layers.** Measured on 8 photos (2,116 soft tokens), LM-input
space, bf16 `embed_vision`:

| variant (vs the bf16 tower) | vision cos (mean / min) | LM cos (mean / min) | LM rel. MSE |
|---|---|---|---|
| int8 weights only | 1.0000 / 1.000 | 1.0000 / 0.999 | 0.0000 |
| int8 weights + Google's norms | 1.0000 / 0.997 | 1.0000 / 0.989 | 0.0001 |
| + int8 input activations | 0.9705 / 0.691 | 0.9113 / 0.134 | 0.1789 |
| + int8 output activations (only) | 0.9947 / 0.836 | 0.9829 / 0.423 | 0.0323 |
| Google's W8A8 (all) | 0.9665 / 0.581 | 0.8986 / 0.090 | 0.2057 |

- **The distance comes from the static per-tensor activation quantization, mostly at the inputs.** The clip ranges
  are set for outlier channels: on one photo, 45% of layer 0's q / k / v inputs and 84% of layer 8's down-projection
  inputs round to 0.
- **The drift grows with depth** (synthetic images): cos 1.000 at layer 0, 0.995 at layer 8, 0.975 at 12, 0.918 at
  14, 0.763 at 15.
- **The mobile `embed_vision` does not compensate:** through it the tower is equally far, LM cos 0.90.
- **Consequences:**
  - A student distilled from this teacher learns these errors.
  - PTQ with Google's `clip` rule inherits the same problem, which is why `pct` / `mse` calibration and QAT are
    compared.
  - Weights are not the issue at 8 bits.

## 9. Commands

```bash
# 0. once, in the onboardvlm env (Daint): the pinned Brevitas
pip install brevitas==0.13.4

# 1. the teacher's precision: students of the fp and of Google's W8A8 teacher, the teacher check, Google's on-device model
bash scripts/slurm/submit_shrink_study.sh --account <project> --study quant --seeds 0,1,2 --evals lmms --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study quant --sizes 16x768,12x512,8x384,4x256 --seeds 0,1,2

# 2. PTQ selection: seed 0, every format x method, val fidelity only (no benchmarks)
bash scripts/slurm/submit_shrink_study.sh --account <project> --study ptq_select --sizes 16x768,12x512,8x384,4x256 -- allow_missing_sources=true
python scripts/check_study.py --study ptq_select --sizes 16x768,12x512,8x384,4x256 --seeds 0

# 3. the chosen method per format, every seed, evaluated (one call per format if the methods differ)
bash scripts/slurm/submit_shrink_study.sh --account <project> --study ptq --sizes 16x768,12x512,8x384,4x256 --formats w8a8 --methods rtn-pct --evals e1,lmms --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study ptq --sizes 16x768,12x512,8x384,4x256 --formats w8a8 --methods rtn-pct
python scripts/raw_scores.py

# 4. QAT from the floating-point student: the distillation recipe of the floating-point runs, seed 0, every format
bash scripts/slurm/submit_shrink_study.sh --account <project> --study qat --sizes 12x384,16x384,12x512,16x512 --evals e1,lmms --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study qat --sizes 12x384,16x384,12x512,16x512 --seeds 0
python scripts/raw_scores.py

# one run by hand (GPU node)
python scripts/ptq.py --runs lit_e2b_it_full280_mse_mx0.0_lr0.001_L8_D384_x1-none_s0 --formats w8a8,w4a8 --methods rtn-clip,gptq-pct
```

`--sizes grid` takes every size of `--depths` x `--widths`. PTQ jobs (`scripts/slurm/ptq_packs.py`) run after the
sources' training: one GPU process per GPTQ or Qronos export, and one per source for its RTN exports and one for its
MSE exports, four processes per node job, longest first. Each job's time limit is sized to its longest process:
1.5 x (5 minutes of start-up + its estimated time), rounded up to 15 minutes, and attempt k of a job gets k times
that. The estimates come from exports measured on GH200 nodes. GPTQ and Qronos pass the calibration images through
the model up to each of the 4 L + 1 layer groups they optimise, so an export takes about c x L^2 seconds, with c = 8.4
(GPTQ), 17.5 (GPTQ, quantized activations), 22.1 (Qronos) and 56.8 (Qronos, quantized activations), nearly the same at
384 and 512 wide. A 16-layer Qronos W8A8 export takes about 4 hours, a 12-layer GPTQ W4 export about 20 minutes.
Spreading the exports over the GPUs gives jobs of a few hours, which a busy queue starts much sooner than the ~20-hour
job a 16-layer source made when all its exports ran in turn on one GPU, and it leaves fewer GPUs idle. Each export is
computed exactly as before; only where it runs changes. `--ptq-time` sets one limit for every PTQ job instead. The jobs
are resumable: each export is written atomically, finished ones are skipped, and a process that runs out of time loses
only the export in progress. Within a process, `scripts/ptq.py` does the cheapest methods first (rtn, mse, gptq,
qronos). Each PTQ run quantizes its source's end-of-training export
once. `--study ptq` on seed 0 finds `--study ptq_select`'s PTQ runs of the chosen methods (the same names) done, and
only evaluates them.

**Debug nodes** (CSCS Alps: 30-minute jobs, **at most 2 jobs per user, pending or running**). `--partition debug`
puts training and PTQ jobs there and `--eval-partition debug` the evaluations, at most 00:30:00 each, 2 attempts by
default (`--retries`). Each attempt continues from the finished exports or benchmarks, but a single PTQ export or
benchmark longer than 30 minutes never finishes there (the launcher warns about PTQ exports). By the estimates above,
at the grid's depths that is Qronos with quantized activations from 8 layers, Qronos without them and GPTQ with them
from 12 layers, and GPTQ without them at 16 layers. A submission that would put more than 2 jobs on debug, attempts
and jobs already there included, submits nothing and says how many it needs (`ONBOARD_VLM_DEBUG_MAX_JOBS` sets the
limit). An evaluation job there runs each suite benchmark over all 4 GPUs (`trajectory_eval.py --lmms_dp`: one
process per GPU, each on a share of the questions, the scores of a single-process run), about 4x faster per
benchmark; on one GPU, POPE takes up to ~30 minutes. Measured that way on GPTQ students (12x384, W8A8 and W4A8), in
minutes: ChartQA 9.4-10.0, TextVQA 7.3-8.0, POPE 7.3, CV-Bench 2D 1.8 and 3D 1.5-1.7, VizWiz ~6 (from its progress
when the job was cut off); floating-point students: POPE 6-8, CV-Bench 3D 1.4. The quantized tower costs nothing
measurable next to the language model's generation. The six benchmarks take ~35 minutes: more than a debug job, so
each student takes two jobs of three, ~20 and ~16 minutes:

```bash
--lmms-tasks chartqa,textvqa_val,cv_bench_3d     # job 1
--lmms-tasks pope,vizwiz_vqa_val,cv_bench_2d     # job 2
```

A job of the second group for a student is not submitted while one of the first is queued (queued evaluations are
tracked per student): submit the same group for two students at a time.

**Many evaluations on debug: `scripts/slurm/debug_evals.sh`.** It takes the launcher's options and keeps debug fed
from a login node: every 5 minutes, it submits the evaluations still to run, one student per 30-minute job
(`--per-node 1 --retries 1`), while debug has room (2 jobs). A student whose job ran out of time keeps its finished
benchmarks and is submitted again for the rest, at most `--tries` (4) jobs. Students waiting for a job elsewhere
(e.g. their PTQ on normal nodes, whose single exports may exceed 30 minutes) are submitted once it has finished. It
stops when every evaluation is done. `--background` detaches it (it survives logging out) and prints its log and
process id. Run it once per group of benchmarks (above), the second once the first has stopped.

```bash
bash scripts/slurm/debug_evals.sh --background --account <project> --study ptq --sizes 12x384,16x384 --seeds 0 --formats w8a8,w4,w2 --methods gptq-pct --evals lmms --lmms-tasks chartqa,textvqa_val,cv_bench_3d -- allow_missing_sources=true
```

**What happened to the evaluation jobs: `scripts/slurm/eval_status.sh`.** The launcher's `--status` says only whether
a student has a result for every benchmark. This says why not, from Slurm's accounting, the logs and the result files
(read-only): per job, its state, exit code, run time against its limit, its students and one line per benchmark
(`ok (<minutes> min ...)` or `FAILED (..., see <log>)`), and the end of its log when it did not complete (the cause,
e.g. the time limit); per student, the benchmarks with a result and those started without one, with the end of their
own log (the error). The minutes per benchmark show whether a student fits one 30-minute job.

```bash
bash scripts/slurm/eval_status.sh --study ptq --days 1
bash scripts/slurm/eval_status.sh --study ptq --only L12_D384_x1-none-w8a8ptq
watch -n 30 bash scripts/slurm/eval_status.sh --job <id> --lines 1   # a running job: its benchmarks so far, and the progress of the current one
```

**What the PTQ jobs are doing: `scripts/slurm/ptq_status.sh`** (read-only). Per job (every attempt: a retry has the
same name and continues where the previous one stopped): its state and run time against its limit; per GPU process,
its source run and exports (`<format>:<method>`) and the lines `scripts/ptq.py` printed: one per export, when it is
written (seconds, export check, val fidelity float -> quantized). An export is written whole, at its end: between two
lines the process is computing (GPTQ ~8.4 s x L^2 per export, ~17.5 s x L^2 with quantized activations: 36 and 75
minutes at 16 layers). A running job also shows when each log was last written and a last line that is not one of
these (an error); one that did not complete, the end of its logs. Then its PTQ runs: complete
(`students/<run>/student.safetensors`, written last; then they can be evaluated) or not.

```bash
bash scripts/slurm/ptq_status.sh --study ptq --days 1
watch -n 60 bash scripts/slurm/ptq_status.sh --job <id>    # a running job
```

**The results so far:** `scripts/raw_scores.py` (columns S = format, Q = PTQ method; `-` = not evaluated yet).
Its memory columns are those of the row's precision: `weights` and `resident` (all weights + the activation peak)
shrink with the format; the layer-wise `peak` does not, because the largest activations (the attention scores and
softmax unfused, the MLP's [N, 4D] tensors fused) are floating point in every format (Google's).

```bash
python scripts/raw_scores.py --models 12x384,16x384,12x512,16x512 --init teacher --final
```

**Many evaluations: short jobs on normal nodes.** `--per-node 1 --eval-time 01:00:00` gives one job per student: its
six benchmarks spread over the node's 4 GPUs, one per GPU (as the floating-point students were evaluated). That is
~30-40 minutes, estimated from the measured 1-2 hours of a job of four students; POPE, the longest, takes up to ~30
on one GPU. A short job starts sooner in a busy queue.

```bash
S="bash scripts/slurm/submit_shrink_study.sh --account <project>"
$S --study ptq_select --sizes grid --status -- allow_missing_sources=true   # check first: nothing to train
$S --study ptq_select --sizes grid -- allow_missing_sources=true
python scripts/check_study.py --study ptq_select --sizes grid --seeds 0
$S --study ptq --sizes grid --seeds 0 --formats w8a8 --methods <chosen> --evals lmms --lmms-tasks six --per-node 1 --eval-time 01:00:00 -- allow_missing_sources=true
```

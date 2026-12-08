# Quantization: Google's W8A8 vision tower, quantized teachers and students

The study (`submit_shrink_study.sh --study quant`) is the cartesian product (floating-point | quantized teacher) x
(floating-point | quantized student). The quantized teacher is Google's own quantized vision tower. The quantized
student uses Google's format. Code: `onboard_vlm/quant.py`. Checks: `scripts/check_quant_teacher.py` and
`scripts/check_study.py --study quant`.

## 1. How Google quantizes Gemma 4 E2B / E4B

The following was read off the checkpoints at the pinned revisions in `onboard_vlm/quant.py`.

| release | language model | vision tower |
|---|---|---|
| `-qat-q4_0-unquantized`, `-qat-q4_0-gguf` | Q4_0 (QAT) | bf16 (GGUF mmproj BF16) |
| `-qat-w4a16-ct` (compressed-tensors, vLLM) | int4 weights | bf16 (every vision module in `ignore`) |
| `-qat-mobile-transformers` (on-device, "wNa8o8") | 2 / 4 / 8-bit weights, static int8 activations, int8 KV cache | **W8A8** |

**Google's W8A8 vision tower** has the following format:

- **Quantized linears.** Each of the 7 linears of every encoder layer (q, k, v, o, gate, up, down) is quantized.
  - Weights are int8, with one symmetric fp32 `weight_scale` per output channel.
  - Activations are static, symmetric int8 at the input and at the output of the linear, each with one fp32 scale
    per tensor (`input_activation_scale`, `output_activation_scale`).
  - The patch embedder, the norms, attention, the softmax and `embed_vision` stay in floating point.
- **The activation scales are Gemma 4's own clip bounds.** The bf16 checkpoint's clipped linears store ranges of
  [-128 s, 127 s], and the rule `s = max(|min| / 128, max / 127)` gives Google's stored scale for all 224 ranges.
  The only difference is the bf16 rounding of the bounds, below 0.5%.
- **The int8 weights are `round(bf16 weight / weight_scale)` of the bf16 release.** This holds for all
  150,994,944 weights, so the vision weights themselves were not retrained. The scales are 1.5–2x the per-channel
  max / 127. The q / k norms are rebalanced, which changes nothing: with int8 weights and Google's norms the tower
  equals the bf16 one, cos 1.0000.
- **Sizes.** The tower stores 184,374,144 bytes in W8A8 against 334,730,112 in bf16 (`w8a8_weight_bytes`, tested).
  E2B and E4B share the same vision tower.
- **The mobile `embed_vision` was retrained** (fp32). It differs from the bf16 one: LM cos 0.956 on the same
  tokens.

## 2. PTQ or QAT

**QAT is the method; PTQ is a baseline.**

- **QAT** (`student.quant=w8a8`, runs `<name>-w8a8qat`):
  - the student trains in Google's format from step 0, with straight-through rounding;
  - weight scales are `max |w| / 127` per output channel, recomputed from the current weights at every step (the
    `memoryless_minmax` observer of Google's compressed-tensors release);
  - activation scales come from the student's own inherited clip bounds, with Google's rule.

  The distillation loss therefore sees the deployed arithmetic.
- **PTQ** (`scripts/ptq_export.py`, runs `<name>-w8a8ptq`) applies exactly that quantization to a trained
  floating-point student, without training. It is evaluated only.

The comparison shows what training in the format buys. Google's own release points the same way: its weights are
round-to-nearest, but its scales and the rest of the model come from QAT. Section 4 shows why PTQ alone can be
costly for this format.

`W8A8Linear` computes in the integer domain: `acc = q_x @ q_w^T` is exact in fp32, as in an int32 accumulator.

## 3. The quantized teacher

The quantized teacher (`teacher=gemma4_e2b_w8a8`) is Google's W8A8 vision tower itself, tensor for tensor
(`load_google_w8a8`). It is followed by the **bf16** checkpoint's `embed_vision`. Every condition of the factorial is
evaluated in the same VLM, the bf16 E2B with the student grafted in, so only the teacher's tower changes between
teacher conditions. The targets are therefore in that VLM's input space.

Two references are evaluated on the benchmarks next to the students (`scripts/raw_scores.py`):

- **`teacher W8A8 (Google)`**: the bf16 VLM with Google's W8A8 tower. This is the quantized teacher itself.
- **`Google on-device (mobile)`**: Google's whole mobile model (W8A8 tower, its own `embed_vision`, quantized
  language model, its own processor). It runs through lmms-eval's Gemma 4 code path (`onboard_gemma4
  vision_quant=google_mobile`). This is what the W8A8 tower scores in the model Google built it for.

**Loading Google's mobile model with transformers.** transformers 5.23–5.27 cannot load it as published:
`QuantizedEmbedding` creates `embed_tokens_per_layer.embedding_scale` as `[262144, 1]`, while the checkpoint
stores `[262144, 35]`, one scale per token and layer. Its dequantization already handles block-wise scales.

`load_google_mobile_vlm` therefore:

- loads with `ignore_mismatched_sizes`;
- puts that one tensor back from the checkpoint;
- fails on any other mismatched, missing or unexpected key.

Loaded this way, the model describes photos correctly. It took about 2.5 minutes per answer on CPU.

## 4. What the checkpoints show (real photos, 280 tokens)

These numbers are measured.

**Implementation: our teacher is transformers' implementation of Google's checkpoint, layer by layer.** On real
photos:

- each of the 112 W8A8 layers was given its own input from inside transformers' tower;
- 2.0e-6 of 1.2e9 outputs differ from transformers' `QuantizedLinear`, by exactly one int8 level: a rounding tie,
  fp32 sums in another order.

End to end the two implementations do not agree to 1e-3, because of the next point.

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
- **The mobile `embed_vision` does not compensate:** through it the W8A8 tower is equally far, LM cos 0.90 and
  rel. MSE 0.20.
- **The drift grows with depth** (synthetic images): cos 1.000 at layer 0, 0.995 at layer 8, 0.975 at 12, 0.918 at
  14, 0.763 at 15.
- **This sensitivity also amplifies rounding ties:** the two implementations differ end to end by much more than
  their 2e-6 one-level ties.

What this means for the study:

- the W8A8 teacher is a genuinely different, degraded teacher, not a near-copy of the bf16 one;
- a student distilled from it learns these errors;
- PTQ of a student with inherited clip ranges inherits the same problem; QAT can adapt to it.

`check_quant_teacher.py` measures all of this on the corpus val split, per source.

## 5. Conditions and run names

| teacher | student | run | trained |
|---|---|---|---|
| fp | fp | `lit_e2b_it_..._x1-none_s<seed>` (the grid's) | yes |
| fp | W8A8 QAT | `lit_e2b_it_..._x1-none-w8a8qat_s<seed>` | yes |
| W8A8 | fp | `lit_e2b_it_w8a8_..._x1-none_s<seed>` | yes |
| W8A8 | W8A8 QAT | `lit_e2b_it_w8a8_..._x1-none-w8a8qat_s<seed>` | yes |
| fp | W8A8 PTQ | `lit_e2b_it_..._x1-none-w8a8ptq_s<seed>` | no (quantized) |
| W8A8 | W8A8 PTQ | `lit_e2b_it_w8a8_..._x1-none-w8a8ptq_s<seed>` | no (quantized) |

Sizes default to 16x768, 12x512, 8x384 and 4x256 (`--sizes`), with 3 seeds and teacher init. Step 0 is evaluated
once, on the W8A8 student of the floating-point teacher (seed 0). The floating-point step 0 is the grid's, and
`check_study.py` checks that step 0 is the same file for either teacher. Every run uses the
grid's recipe except for the teacher and the student's precision. The launcher compares overrides before
submitting, and `check_study.py` compares the saved configurations.

## 6. Commands

```bash
bash scripts/slurm/submit_shrink_study.sh --account <project> --study quant --seeds 0,1,2 --evals lmms --lmms-steps first,last --first-seeds 0 --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study quant --sizes 16x768,12x512,8x384,4x256 --seeds 0,1,2
python scripts/raw_scores.py
```

The launcher also submits:

- the teacher check (`checks/quant_teacher_e2b.json`);
- the references (`trajectories/_teacher_e2b_w8a8`, `lmms_eval/control_full/gemma4_mobile_e2b`);
- the PTQ job after its sources are trained.

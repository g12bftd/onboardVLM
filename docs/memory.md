# Memory of the vision students, operation by operation

`onboard_vlm/memory_model.py` computes the memory a `gemma4_shrink` student allocates, counting every operation of its
forward pass. `scripts/memory_table.py` produces the tables, and `scripts/raw_scores.py` adds the columns to the results
table. Tests: `tests/test_memory_model.py`. The measured memory of PyTorch itself (allocator and live tensors) is
another table, `scripts/vision_memory.py` (`--study memory`); how the two relate is under "Validation" below.

## The method (the DroNet memory sheet)

The network is a list of operations in execution order. Each operation reads input tensors and weights, and writes
output tensors out of place. A tensor is allocated from the operation that writes it to the last operation that reads
it. Graph inputs are allocated from the start, and the output until the end. For each operation:

    allocated(op) = input bytes + output bytes + held bytes + weight bytes(op)

* **held** = every other tensor alive across the operation. In DroNet these are the bypass branches; in the ViT they
  are the residual stream, the RoPE tables, the values waiting for the attention, and so on.
* **weight bytes(op)** = the weights of that operation only. This is DroNet's / DORY's layer-wise allocation: weights
  are brought in for the layer that uses them.

The definitions built on it:

* **peak** = max over operations of allocated(op). This is the sheet's "Max ... <- You need this".
* **resident peak** = every weight in memory + the activation peak (max of input + output + held). This is what a
  runtime that loads the whole encoder needs.
* **complete allocation** = every tensor and every weight in its own buffer, with no reuse. This is the sheet's
  "stupid complete allocation".

The test reproduces the sheet's first table, DroNet with bypass branches at 8 bits, exactly. Per-layer values:

    399856, 400000, 109216, 129216, 121024, 49248, 78496, 43680, 90816, 170816, 31552, 18818

It also reproduces max 400000, 319,520 parameters, 41,103,104 MACs and the complete allocation of 909,842. The second
table ("Dory Allocator", 80100 ... 2354) is reproduced as well. The sheet's third table is not reproduced: it mixes
162×162 and 162×122 sizes and copies cells from table 1.

## What is modelled

**Scope.** The vision tower only, as transformers' `Gemma4VisionModel` runs it: patch embedder, encoder, pooler (with
the cast back to the working dtype). Students narrower than 768 add their head D→768. The multimodal embedder that
projects the vision tokens into the language model is outside the tower and is not counted. Gemma 4 E2B and E4B have
the same vision configuration: 16 layers × 768, 12 heads of 64, MLP 3072, 10240 position rows, clipped linears and
`standardize = False`. The teacher row and every student number therefore hold for both.

**Input.** One unpadded image of `N` patches, batch 1. The peak is reported for the worst-case image of a token budget:
the most patches any shape of the input domain has at that budget (`max_patches`). At 280 tokens that is 2520 patches
(1344×480 pixels, 280 tokens); at 1120 tokens it is 10080 patches.

**Symbols.**

| Symbol | Meaning |
|---|---|
| `D` | width |
| `H = D/64` | heads |
| `d = 64` | head dim |
| `F = 4D` | MLP width |
| `L` | layers |
| `T = N/9` | tokens |
| `P = 10240` | rows of each position table |
| `f = 2` | bytes of a floating-point tensor element (bf16, Google's float precision) |
| `a = c/8` | bytes of a `c`-bit quantized activation |

**Precision `w<b>a<c>`** (`b, c` in {2, 4, 8, 16}):

* **Weights.** The 7 linears per layer use `b`-bit weights in Google's layout: packed integers, an fp32 scale per
  output channel, and an fp32 input and output activation scale. With `b = 16` they are bf16. The student's output
  head uses 8-bit weights in every quantized format. Everything else is bf16: the patch projection and position table
  (Google does not convert them), and the norms.
* **Activations, `c < 16`.** The input of each linear is quantized to `c` bits and its output is `c`-bit, then
  dequantized. This is static per-tensor quantization, as Google's W8A8 tower does, and the integer grid replaces
  Gemma 4's float clip.
* **Activations, `c = 16`.** Floating point, and the float clip is kept (4 bf16 bounds per linear).
* **Everything else is bf16.** Attention scores, softmax, norms, RoPE, residuals and GELU are never quantized: Google's
  executor replaces only the linears.
* **Our formats.** `fp = w16a16`, `w8a8`, `w4a8`, `w2a8` and the weight-only `w8 = w8a16`, `w4`, `w2`.
* **a2 / a4.** These are arithmetic only. transformers' executor quantizes activations to 8 bits.

**Shared weights** (`VitSpec.shared`). A looped student (`share_pattern: cycle`, `docs/looped.md`) or weight
multiplexing without transforms computes, in layer `j`, with the attention and MLP weights (q / k / v norms included)
of another layer, stored once. Every layer still runs all its operations, so the operations, MACs and activations are
those of the unshared student of the same depth; the weights are counted once, named after the layer that holds them,
and each layer keeps its four residual-stream norms. With layer-wise weights the peak is the unshared student's; with
resident weights it is lower by the weights not stored. MiniViT's per-layer transforms are not modelled
(`spec_from_student` refuses them).

## Every operation, component by component

Bytes are for one operation. MACs are counted for the matrix products only, as in the sheet.

### Inputs (allocated from the start)

| tensor | shape | bytes | alive until |
|---|---|---|---|
| `pixels` | [N, 768] | 768·N·f | the rescale |
| `positions` (x, y), int64 | [N, 2] | 16·N | the pooler (read by the position lookups, the RoPE tables and the pooling) |

### Patch embedder: 6 operations

| # | operation | reads | writes | weights | MACs |
|---|---|---|---|---|---|
| 1 | `rescale`: `2·(x − 0.5)` | pixels | [N, 768] | — | — |
| 2 | `input_proj`: Linear 768→D | rescaled | [N, D] | 768·D·f (bf16 in every format) | N·768·D |
| 3 | `position_x`: lookup of the x table | positions | [N, D] | table[0]: P·D·f | — |
| 4 | `position_y`: lookup of the y table | positions | [N, D] | table[1]: P·D·f | — |
| 5 | `position_add`: x + y | 2 × [N, D] | [N, D] | — | — |
| 6 | `add`: patch + position embeddings | 2 × [N, D] | `hidden.0` [N, D] | — | — |

A lookup holds the whole half table as its weight. The table is stored that way: 10240 rows, of which images of the
domain use at most 99 (280 tokens) or 198 (1120 tokens).

### RoPE tables: 2 operations, once for all layers

`cos` and `sin`, each [N, d] in bf16, are computed from the positions and `inv_freq` (d/4 fp32 values, a constant). The
encoder computes them once. They stay allocated until the last layer's key RoPE: 2·N·d·f bytes held across every layer.

### One encoder layer: 37 operations

Each linear is `[in] → linear → [out]`, three operations:

* **Float activations:** clamp in (2 bf16 bounds), linear, clamp out (2 bounds). These are Gemma 4's clipped linears.
* **Quantized activations:**
  * quantize in: reads [rows, fin] at f bytes, writes it at a bytes;
  * linear: reads a bytes, writes [rows, fout] at a bytes;
  * dequantize out: writes f bytes.

  The quantize step reads the input scale, the dequantize step reads the output scale.

The linear's own weights:

* **`b < 16`:** `fout·⌈fin·b/8⌉` (packed) + 4·fout (scale) + 8 (activation scales).
* **`b = 16`:** `fin·fout·f`, plus 8 when activations are quantized.

| # | operation | writes | weights | MACs |
|---|---|---|---|---|
| 1 | `input_layernorm` (RMSNorm, scale D) | n1 [N, D] | D·f | — |
| 2–4 | `q_proj` (in, linear D→D, out) | [N, D] | linear | N·D·D |
| 5 | `q_norm` (RMSNorm per head over d, scale d) | [N, H, d] | d·f | — |
| 6 | `q_rope` (reads q, cos, sin; both halves of the 2-D RoPE) | [N, H, d] | — | — |
| 7–11 | `k_proj` (3), `k_norm`, `k_rope`: as q | [N, H, d] | | N·D·D |
| 12–15 | `v_proj` (3), `v_norm` (RMSNorm without scale) | [N, H, d] | linear | N·D·D |
| 16 | `scores` = q·kᵀ (scaling 1.0) | [H, N, N] | — | H·N²·d |
| 17 | `softmax` | [H, N, N] | — | — |
| 18 | `context` = probs·v | [N, D] | — | H·N²·d |
| 19–21 | `o_proj` (3) | [N, D] | linear | N·D·D |
| 22 | `post_attention_layernorm` | [N, D] | D·f | — |
| 23 | `attention_residual_add` | [N, D] | — | — |
| 24 | `pre_feedforward_layernorm` | n2 [N, D] | D·f | — |
| 25–27 | `gate_proj` (3), D→F | [N, F] | linear | N·D·F |
| 28 | `gelu` (tanh) | [N, F] | — | — |
| 29–31 | `up_proj` (3), D→F | [N, F] | linear | N·D·F |
| 32 | `gate_x_up` | [N, F] | — | — |
| 33–35 | `down_proj` (3), F→D | [N, D] | linear | N·F·D |
| 36 | `post_feedforward_layernorm` | [N, D] | D·f | — |
| 37 | `mlp_residual_add` | `hidden.i+1` [N, D] | — | — |

The order is transformers'. In the attention: q (projection, norm, RoPE), then k, then v. In the MLP:
`down(gelu(gate(x)) · up(x))`.

What is held across these operations:

* the residual stream, across the attention and across the MLP;
* n1, across the q, k and v projections;
* the rotated q and k, until the scores;
* v, until the context;
* gelu(gate), until the product;
* n2, across gate and up;
* cos, sin and the positions, throughout.

### Pooler and head: 3 + (1 or 2) operations

| operation | writes | notes |
|---|---|---|
| `pooler.average` | [T, D], bf16 | the mean of each 3×3 group of patches, read with the positions |
| `pooler.scale` (× √D) | [T, D] in **fp32** | transformers scales in fp32 and returns fp32 |
| `pooler.cast` | [T, D], bf16 | Gemma4VisionModel casts back to the working dtype |
| `head`: Linear D→768 (students with D ≠ 768) | [T, 768] | 8-bit weights when quantized; its input is quantized with `c < 16`; its output stays float, handed to the LM; no clip |

Per student: 6 + 2 + 37·L + 3 + (1, or 2 with quantized activations) operations. Examples: 602 for 16×768 in bf16, 160
for 4×256 W8A8.

### Not counted (and why)

* **Identities for one unpadded image.** These compute nothing, and a deployment graph removes them by constant
  folding:
  * the padding handling: `padding_positions`, `where` and `masked_fill` on padding, `clamp(min=0)` of the
    (non-negative) position ids, the strip of padded tokens;
  * `× 1.0`, Gemma 4's attention scaling;
  * casts to the dtype a tensor already has.

  There is no attention mask at all. For an unpadded image, `create_bidirectional_mask` returns `None`, with eager and
  SDPA alike, so nothing is added to the scores.
* **Layout operations.** Views, reshapes, transposes, and `contiguous` copies (`transpose(1, 2).contiguous()` after the
  attention). A runtime writes the layout the next operation reads.
* **Intermediates inside one operation.** A kernel keeps these in registers and writes only the result:
  * the input rescale `2·(x − 0.5)` is one elementwise operation. Eager runs it in two steps, each with the same
    working set (one [N, 768] tensor in, one out);
  * RMSNorm computes in fp32 and writes the working dtype;
  * the RoPE tables compute in fp32 (angles, cos, sin, the H-H-W-W layout) and are written in the working dtype;
  * each RoPE application computes `x·cos + rotate_half(x)·sin` on each half (x, then y) in the working dtype. The
    products, the negated and concatenated halves, and the split and concatenation of the two halves are
    intermediates;
  * the softmax accumulates in fp32 and writes the working dtype. Eager PyTorch writes the probabilities as an fp32
    [H, N, N] tensor and then casts them, which costs H·N²·4 bytes more in bf16;
  * the pooler's dense one-hot `[N, T]` averaging matrix and its fp32 copy of the hidden states are one way to compute
    the average, which reads `[N, D]` and writes `[T, D]`.
* **Tensors that Python keeps alive in eager PyTorch.** Here a tensor lives until its last reader. Eager also keeps
  q and k until the attention returns, and the probabilities until `o_proj` has run (they are returned with the
  output). It keeps the input norm's output across the attention, and the patch embeddings for the whole forward
  (`inputs_embeds`, read only for its dtype).

## The peak, in closed form

**Attention as written (`unfused`, the default).** The peak is layer 0's softmax. It holds:

* the scores and the probabilities, H·N² each;
* v;
* the residual stream;
* cos, sin and the positions.

    peak = 2·H·N²·f + 2·N·D·f + 2·N·d·f + 16·N

For 4×256 at 2520 patches this is 104,872,320 bytes (100.0 MiB). The test checks it by hand.

The peak does not depend on the depth `L`. Layers run one after the other, so nothing accumulates across layers except
the residual stream. It does not depend on the precision either. Google's scheme leaves the attention in bf16, and
quantization only shrinks the weights and the tensors around the linears, which are never alive at the softmax.

**Fused (flash) attention (`fused`).** There is no score matrix. The peak moves to the MLP's `gate_x_up`, which holds
gelu(gate), up, their product, the residual, cos, sin and the positions:

    peak = 3·N·F·f + N·D·f + 2·N·d·f + 16·N

For 4×256 this is 17,458,560 bytes (16.6 MiB). With float activations, `up_proj`'s output clamp ties it, plus its
4-byte bounds.

**`per_head`.** One head at a time; the heads' contexts are kept until they are concatenated.

**Resident.** All weights + the activation peak. Here depth and precision matter.

## The numbers: every student, worst-case image of 280 tokens (2520 patches), MiB

Weights (W) are the bytes of every stored tensor in that precision. For 16×768 they equal Google's bf16 vision tower
(334,730,112 B) and Google's W8A8 tower (184,374,144 B) exactly. Peak is the DroNet/DORY layer-wise peak, the same in
every precision. Resident is all weights + the activation peak.

| student | params (M) | GMACs | W fp | W w8a8 | W w4a8 | W w2a8 | W w8 / w4 / w2 | peak | peak fused | resident fp | res. w8a8 | res. w4a8 | res. w2a8 | res. fused fp | res. fused w2a8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2x256 | 7.74 | 12.3 | 14.8 | 12.6 | 11.6 | 11.1 | 12.6 / 11.6 / 11.1 | 100.0 | 16.6 | 114.8 | 112.6 | 111.6 | 111.1 | 31.4 | 27.7 |
| 4x256 | 9.84 | 24.1 | 18.8 | 14.6 | 12.6 | 11.6 | 14.6 / 12.6 / 11.6 | 100.0 | 16.6 | 118.8 | 114.6 | 112.6 | 111.6 | 35.4 | 28.3 |
| 8x256 | 14.03 | 47.7 | 26.8 | 18.7 | 14.7 | 12.7 | 18.7 / 14.7 / 12.7 | 100.0 | 16.6 | 126.8 | 118.7 | 114.7 | 112.7 | 43.4 | 29.3 |
| 12x256 | 18.23 | 71.3 | 34.8 | 22.7 | 16.7 | 13.7 | 22.7 / 16.7 / 13.7 | 100.0 | 16.6 | 134.8 | 122.8 | 116.8 | 113.8 | 51.4 | 30.4 |
| 16x256 | 22.43 | 94.9 | 42.8 | 26.8 | 18.8 | 14.8 | 26.8 / 18.8 / 14.8 | 100.0 | 16.6 | 142.8 | 126.8 | 118.8 | 114.8 | 59.4 | 31.5 |
| 2x384 | 13.18 | 22.5 | 25.1 | 20.4 | 18.1 | 17.0 | 20.4 / 18.1 / 17.0 | 149.7 | 24.6 | 174.8 | 170.1 | 167.8 | 166.7 | 49.8 | 41.7 |
| 4x384 | 17.90 | 44.1 | 34.1 | 24.9 | 20.4 | 18.2 | 24.9 / 20.4 / 18.2 | 149.7 | 24.6 | 183.8 | 174.6 | 170.1 | 167.9 | 58.8 | 42.8 |
| 8x384 | 27.34 | 87.4 | 52.2 | 34.0 | 25.0 | 20.5 | 34.0 / 25.0 / 20.5 | 149.7 | 24.6 | 201.8 | 183.7 | 174.7 | 170.2 | 76.8 | 45.2 |
| 12x384 | 36.79 | 130.7 | 70.2 | 43.1 | 29.6 | 22.9 | 43.1 / 29.6 / 22.9 | 149.7 | 24.6 | 219.9 | 192.8 | 179.3 | 172.6 | 94.8 | 47.5 |
| 16x384 | 46.23 | 174.0 | 88.2 | 52.2 | 34.2 | 25.2 | 52.2 / 34.2 / 25.2 | 149.7 | 24.6 | 237.9 | 201.9 | 183.9 | 174.9 | 112.8 | 49.9 |
| 2x512 | 19.67 | 35.2 | 37.5 | 29.2 | 25.2 | 23.2 | 29.2 / 25.2 / 23.2 | 199.4 | 32.6 | 236.9 | 228.6 | 224.6 | 222.6 | 70.2 | 55.8 |
| 4x512 | 28.06 | 69.4 | 53.5 | 37.2 | 29.2 | 25.2 | 37.2 / 29.2 / 25.2 | 199.4 | 32.6 | 252.9 | 236.6 | 228.6 | 224.6 | 86.2 | 57.9 |
| 8x512 | 44.84 | 137.7 | 85.5 | 53.4 | 37.4 | 29.4 | 53.4 / 37.4 / 29.4 | 199.4 | 32.6 | 284.9 | 252.7 | 236.7 | 228.7 | 118.2 | 62.0 |
| 12x512 | 61.63 | 206.0 | 117.6 | 69.5 | 45.5 | 33.5 | 69.5 / 45.5 / 33.5 | 199.4 | 32.6 | 316.9 | 268.9 | 244.9 | 232.9 | 150.2 | 66.1 |
| 16x512 | 78.42 | 274.3 | 149.6 | 85.6 | 53.6 | 37.6 | 85.6 / 53.6 / 37.6 | 199.4 | 32.6 | 348.9 | 285.0 | 253.0 | 237.0 | 182.2 | 70.2 |
| 2x768 | 35.20 | 68.6 | 67.1 | 49.2 | 40.2 | 35.7 | 49.2 / 40.2 / 35.7 | 298.7 | 48.6 | 365.9 | 347.9 | 338.9 | 334.4 | 115.8 | 84.4 |
| 4x768 | 54.08 | 135.6 | 103.1 | 67.3 | 49.3 | 40.3 | 67.3 / 49.3 / 40.3 | 298.7 | 48.6 | 401.9 | 366.0 | 348.0 | 339.0 | 151.8 | 88.9 |
| 8x768 | 91.84 | 269.8 | 175.2 | 103.5 | 67.5 | 49.5 | 103.5 / 67.5 / 49.5 | 298.7 | 48.6 | 473.9 | 402.2 | 366.2 | 348.2 | 223.8 | 98.1 |
| 12x768 | 129.60 | 403.9 | 247.2 | 139.7 | 85.7 | 58.7 | 139.7 / 85.7 / 58.7 | 298.7 | 48.6 | 545.9 | 438.4 | 384.4 | 357.4 | 295.8 | 107.3 |
| 16x768 (teacher) | 167.36 | 538.1 | 319.2 | 175.8 | 103.8 | 67.8 | 175.8 / 103.8 / 67.8 | 298.7 | 48.6 | 618.0 | 474.6 | 402.6 | 366.6 | 367.9 | 116.5 |

The weight-only `w<b>` stores 56·L bytes more than `w<b>a8`: the float clip bounds it keeps (7 linears × 4 bounds × 2
bytes per layer). That difference does not show at this precision.

**The position table.** In every row it is 2·10240·D·2 bytes: 10.0 MiB at D = 256 and 30.0 MiB at D = 768. That is most
of a small quantized student: for 2×256 W2A8 it is 10.0 of 11.1 MiB.

## Validation (tests/test_memory_model.py)

* **The DroNet sheet.** Both tables are reproduced exactly: every per-layer total, the max, parameters, MACs and the
  complete allocation. The bypass branches are held across their blocks.
* **The student's own forward.** Forward hooks on every `nn.Linear` and RMSNorm of a real `gemma4_shrink` student (two
  widths, with and without head) show the same modules, in the same order, with the same input and output elements as
  the graph's operations.
* **MACs.** PyTorch's FLOP counter on the eager forward gives exactly 2 × (the graph's MACs + the one-hot pooling
  product the graph replaces by an average).
* **Parameters and weight bytes.** These are exactly the model's parameters, exactly `weight_bytes(student, format)`
  (the exports' bytes) in every format, and exactly Google's bf16 and W8A8 vision towers for 16×768.
* **PyTorch's live tensors, to the byte.** The test measures the eager forward with `_LiveTensorMemory`, in fp32 and in
  bf16, on two image sizes. The measured peak is exactly the graph's working set at the same operation, minus the
  inputs (which exist before the measurement), plus the tensors that "Not counted" names. Nothing else is in it:
  * at the softmax (from layer 1 on, where the residual is no longer the patch embeddings): the fp32 probabilities
    (bf16 only, H·N²·4), four [N, D] tensors that Python keeps (q, k, the input norm's output, the patch embeddings)
    and two bool masks [N];
  * at the input rescale: x − 0.5 stands where the graph has the pixels, plus a bool mask [N].

  In bf16, eager PyTorch therefore needs about twice the graph's peak, almost all of it the fp32 probabilities. By the
  same count, 4×256 at 2520 patches needs 211,604,400 B beyond its inputs, against the graph's 104,872,320 B (2.02×).
  `scripts/vision_memory.py` measures that implementation.
* **Hand computation.** The closed forms above, for unfused and fused attention, and the operation counts.
* **Shared weights.** For looped students (2 x 2, 2 x 3) and multiplexing without transforms: the forward hooks see the
  shared modules where the graph reads the shared weights; parameters are the model's own; operations, MACs and the
  layer-wise peak are the unshared student's; the resident peak is lower by exactly the weight bytes not stored.
* **The workbook** (`scripts/memory_workbook.py`). Every dimension, bit width, byte count and MAC count of the workbook is
  an expression of its inputs that gives the graph's value, both at the student's sizes and at a probe with all sizes
  distinct (fp, w8a8, w4, w2a8; unfused and fused attention). Recalculated in LibreOffice, the 16×384 workbook matches
  `memory_model.py` on every operation (inputs, outputs, held, weights, allocated) and every tensor. Both DroNet tables
  match the sheet layer by layer. With the inputs changed to width 512, 2187 patches and 4-bit weights, every
  operation matches the 16×512 W4A8 graph.

## Commands

```bash
python scripts/memory_table.py   # all 20 sizes x 16 precisions x 3 attentions at 280 tokens -> $ONBOARD_VLM_OUT/tables/memory_model.{json,csv,md}
python scripts/memory_table.py --depths 4 --widths 256 --precisions w8a8 --attention unfused --ops --out /tmp/m   # the per-operation table
python scripts/raw_scores.py     # the results table with the peak and resident columns (--memory_budget, --memory_attention)
python scripts/memory_workbook.py   # the calculation as an Excel workbook: 16 x 384, BF16 and W8A8, every operation, tensor and weight as formulas, with the DroNet sheet's networks
python scripts/raw_scores.py --models 12x384,16x384,12x512,16x512 --init teacher --final --memory_attention fused
```

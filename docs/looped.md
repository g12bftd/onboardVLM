# Looped students: a block of layers applied again

Code: `onboard_vlm/students/gemma4_shrink.py` (`share_pattern: cycle`), `onboard_vlm/memory_model.py` (shared weights).
Study: `scripts/slurm/submit_shrink_study.sh --study loop`. Checks: `scripts/check_study.py --study loop`. Tests:
`tests/test_gemma4_vit.py` (looped students), `tests/test_memory_model.py` (shared weights), `tests/test_configs.py`,
`tests/test_slurm.py`, `tests/test_study_tools.py`, `tests/test_protocol.py` (a looped run of the recipe, end to end).

## 1. The student

A looped student of effective depth `L` has a block of `k` distinct layers. The block is applied `s = L / k` times,
and layer `j` computes with the weights of block layer `j mod k`:

```
student.num_hidden_layers=L student.share_every=s student.share_pattern=cycle student.share_transform=none
                                                         # run name: <name with x<s>-none>-loop, e.g. ..._L12_D384_x6-none-loop
```

- **What is shared.** Each layer's attention (q / k / v / o projections and the q / k / v norms) and its MLP are the
  same module objects as its block layer's. In the model they are held, counted and updated once. A shared tensor's
  gradient is the sum of its uses' gradients (tested). The export (`student.safetensors`) writes a copy under every
  layer's name, because safetensors cannot alias tensors. The copies are identical, and loading ties them again into
  one parameter (tested end to end). The parameter counts and the memory columns count the block once, which is what
  a deployment holds.
- **What is not shared.** Each layer keeps its own four residual-stream RMSNorms (`input_layernorm`,
  `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`): `4 x D` parameters per layer.
  Each pass can thus scale what enters and leaves the shared block differently. Nothing else is added: no per-layer
  transform (`share_transform: none`), no extra embedding of the pass.
- **Everything else** is the `gemma4_shrink` student at `L x D`: Gemma 4's vision code, unchanged (transformers'
  `Gemma4VisionModel`, its patch embedder, position table, pooler and head).
- **Depth.** The block must fit in the teacher (`k <= 16`); the effective depth `L` may exceed it.
- **The other sharing pattern.** `share_pattern: consecutive` is MiniViT's weight multiplexing: `s` consecutive layers
  share their weights, with per-layer transforms.

## 2. The configurations (`--study loop`)

Effective sizes `12x384 16x384 12x512 16x512` (`--sizes`) x blocks `k = 2, 4` (`--loop-blocks`), 3 seeds:

| size | k = 2 | k = 4 |
| --- | --- | --- |
| 12 x D | 2 layers x 6 (`x6-none-loop`) | 4 layers x 3 (`x3-none-loop`) |
| 16 x D | 2 layers x 8 (`x8-none-loop`) | 4 layers x 4 (`x4-none-loop`) |

Each is compared with two untied students of the same width, distilled by the same recipe:

- **untied `L x D`**: the same compute and activations, `s` times the block weights. It answers how much of the
  `L`-layer student a looped one keeps.
- **untied `k x D`**: the same distinct weights, `1 / s` of the compute. It answers what applying the block again buys.

Both are sizes of the grid (`L in {2, 4, 8, 12, 16}`). `--study loop` lists them, and the launcher skips the runs that
are already trained. A `k` that does not divide `L` is skipped (`--loop-blocks 8` gives `16 = 8 x 2` only). `k = 1`
(one layer applied `L` times, the Universal Transformer's sharing) is available (`--loop-blocks 1,2,4`).

Cost (the memory model, `docs/memory.md`; 280 tokens = 2520 patches, bf16, fused attention):

| | params | bf16 weights | peak, layer-wise weights | peak, resident weights | GMACs |
| --- | --- | --- | --- | --- | --- |
| 2 x 384 | 13.2 M | 25.1 MiB | 24.6 MiB | 49.8 MiB | 22.5 |
| 12 x 384 looped 2 x 6 | 13.2 M | 25.2 MiB | 24.6 MiB | 49.8 MiB | 130.7 |
| 12 x 384 looped 4 x 3 | 17.9 M | 34.2 MiB | 24.6 MiB | 58.8 MiB | 130.7 |
| 12 x 384 | 36.8 M | 70.2 MiB | 24.6 MiB | 94.8 MiB | 130.7 |
| 16 x 384 looped 2 x 8 | 13.2 M | 25.2 MiB | 24.6 MiB | 49.8 MiB | 174.0 |
| 16 x 384 looped 4 x 4 | 17.9 M | 34.2 MiB | 24.6 MiB | 58.8 MiB | 174.0 |
| 16 x 384 | 46.2 M | 88.2 MiB | 24.6 MiB | 112.8 MiB | 174.0 |
| 2 x 512 | 19.7 M | 37.5 MiB | 32.6 MiB | 70.2 MiB | 35.3 |
| 12 x 512 looped 2 x 6 | 19.7 M | 37.5 MiB | 32.6 MiB | 70.2 MiB | 206.0 |
| 12 x 512 looped 4 x 3 | 28.1 M | 53.5 MiB | 32.6 MiB | 86.2 MiB | 206.0 |
| 12 x 512 | 61.6 M | 117.6 MiB | 32.6 MiB | 150.2 MiB | 206.0 |
| 16 x 512 looped 2 x 8 | 19.7 M | 37.6 MiB | 32.6 MiB | 70.2 MiB | 274.3 |
| 16 x 512 looped 4 x 4 | 28.1 M | 53.6 MiB | 32.6 MiB | 86.2 MiB | 274.3 |
| 16 x 512 | 78.4 M | 149.6 MiB | 32.6 MiB | 182.2 MiB | 274.3 |

Reading the table:

- **Weights.** A looped student has the weights of its block, plus `4 D` per further layer. The position table
  (`2 x 10240 x D`), the patch embedding and the head are in every student.
- **Peak with layer-wise weights.** The activations dominate, and they are those of the `L`-layer student.
- **Peak with resident weights.** Lower than the untied `L x D` student's by exactly the weights the looped one does
  not store.
- **MACs.** Those of the `L`-layer student.

So a looped student is the memory-limited deployment's question: at the weight memory of a 2- or 4-layer student, how
much of a 12- or 16-layer student does running its block again recover?

## 3. Distillation

The recipe of the floating-point grid, unchanged: `lit_e2b_it_full280_mse_mx0.0_lr0.001`. The launcher and
`check_study.py` check that a looped run differs from the untied `L x D` run in `student.share_every` /
`student.share_pattern` and its name only. That recipe is:

- the MSE between the student's and the teacher's tokens in the LM's input space (after the frozen `embed_vision`),
  final tokens only;
- the same corpus mixture and images (`full280`, no mixup);
- AdamW, lr 1e-3, the cosine schedule, the same number of steps and images per step;
- activation checkpointing (every layer is recomputed in the backward pass: a shared block is recomputed per pass);
- seeds 0, 1, 2.

**Initialisation (`init: teacher`).** The block is the `k` teacher layers that an untied `k`-layer student inherits
(`layer_selection`, uniform), with the kept channels, heads and MLP units of its width. Each pass's norms are copied
from the same teacher layers. At step 0, the looped student is therefore exactly the untied `k x D` student's step 0
applied `s` times (tested bit for bit; `check_study.py` checks it on the exported step 0, tensor for tensor). The
comparison with the untied `k x D` student then isolates what looping does. The initialisation is the same for every
seed: seeds differ in the data order and augmentation, as in the grid. `--init random` is also available (a random
block, shared the same way).

What training has to learn: in the teacher, the block's layers are followed by different layers, and applying them
again starts far from the teacher's function. Distillation adapts the shared weights to serve every pass, with
gradients summed over the passes, and each pass's norms to its position.

**Intermediate-layer losses** (objectives with `layer_map: auto`; not the lit recipe): looped layer `j` is matched to
the teacher layer at its proportional depth (`depth_layers`). It is not matched to the teacher layer its block weights
came from, which repeats.

## 4. Results and checks

- `raw_scores.py`: rows `<L>x<D> loop<k>`, with their own parameters, weight bytes and peaks (the memory model counts
  shared weights once, from the export's config), beside the untied rows of the same width.
- `plot_study.py`: fields `{block}` (distinct layers) and `{loop}` (" (looped: k layers x s)") for labels; `PLOTS` of
  the launcher draws, per width, the six benchmarks against the effective depth.
- `check_study.py --study loop`:
  - step 0 is identical across seeds, and equal to the untied `k`-layer seed-0 step 0, layer `j` as `j mod k`;
  - the recipe is the untied `L`-layer seed-0 run's;
  - the parameters of the three are reported;
  - every run is trained and evaluated.

## 5. Related work

- Universal Transformers (Dehghani et al., ICLR 2019): one layer applied recurrently over depth (`k = 1` here, with a
  fixed number of passes).
- ALBERT (Lan et al., ICLR 2020): one set of layer weights shared by all layers.
- Takase & Kiyono, "Lessons on Parameter Sharing across Layers in Transformers" (arXiv 2104.06022): the `cycle`
  strategy (layer `j` uses parameter set `j mod k`), the pattern used here, besides `sequence` (consecutive layers share).
- MiniViT (Zhang et al., CVPR 2022): consecutive sharing with per-layer transforms (`share_pattern: consecutive`).
- Looped transformers: Giannou et al. (ICML 2023), Yang et al. (ICLR 2024), Saunshi et al. (ICLR 2025).
- Relaxed Recursive Transformers (Bae et al., ICLR 2025): a looped model whose shared block is initialised from a
  pretrained model's layers, as the block here is initialised from the teacher's.

## 6. Commands

```bash
bash scripts/slurm/submit_shrink_study.sh --account <project> --study loop --evals e1,lmms --lmms-tasks six -- allow_missing_sources=true
python scripts/check_study.py --study loop --sizes 12x384,16x384,12x512,16x512 --loop-blocks 2,4 --seeds 0,1,2
python scripts/raw_scores.py
```

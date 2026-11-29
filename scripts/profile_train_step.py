"""Where the time of a training step goes, for the controlled studies' recipe (``+experiment=lit/base``).

Builds the task exactly like ``run_distill.py`` (Hydra config: teacher, student, criterion, checkpointing), feeds it
synthetic batches with the training geometry (one processor shape, ~``tokens_per_batch`` soft tokens, the training
collator), and times each part of a step on one GPU with CUDA events:

    teacher forward | student forward + loss | backward | clip + optimizer step

once with the patch sequence padded to the budget (what training does: 2,520 patches at 280 tokens, with an attention
mask) and once trimmed to the batch's own patches (no padding, no mask), checking that the teacher's tokens agree.
Also: attention alone at the batch's shape with every SDPA backend, with and without the padding mask; the top GPU
kernels of one step (torch.profiler); and, with several GPUs, the all-reduce bandwidth of a gradient-sized buffer.
With several processes each GPU profiles its share of ``--sizes`` in parallel.

    NTASKS=4 sbatch --account=<project> --time=00:30:00 --job-name=ovlm-prof --output=$SLURM_LOG_DIR/%x-%j.out \\
        scripts/slurm/run.sbatch scripts/profile_train_step.py
    python scripts/profile_train_step.py --device cpu --experiment debug/dryrun_embedding --budget 70 --sizes 2x24 \\
        -- student=gemma4_shrink layer_map=auto        # CPU smoke test with the tiny teacher
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

RANK = 0


def say(msg: str = "") -> None:
    for line in str(msg).splitlines() or [""]:
        print(f"[rank{RANK}] {line}", flush=True)


def dist_setup(device: str):
    """``(rank, world, local)``; initialises NCCL when launched as several processes (srun / torchrun)."""
    n = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    if n <= 1 or device != "cuda":
        return 0, 1, 0
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=n, timeout=timedelta(minutes=30))
    return rank, n, local


class Timer:
    """Marks on one stream; ``ms()`` = milliseconds between consecutive marks (CUDA events, or wall clock on CPU)."""

    def __init__(self, cuda: bool):
        self.cuda, self.marks = cuda, []

    def mark(self) -> None:
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.marks.append(e)
        else:
            self.marks.append(time.perf_counter())

    def ms(self) -> list[float]:
        if self.cuda:
            torch.cuda.synchronize()
            return [a.elapsed_time(b) for a, b in zip(self.marks, self.marks[1:])]
        return [1000 * (b - a) for a, b in zip(self.marks, self.marks[1:])]


def build(experiment: str, layers: int, width: int, overrides: list[str]):
    import hydra
    from hydra import compose, initialize_config_dir

    import onboard_vlm  # noqa: F401  (resolvers)

    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        cfg = compose("defaults", overrides=[f"+experiment={experiment}", f"student.num_hidden_layers={layers}",
                                             f"student.hidden_size={width}", "allow_missing_sources=true", *overrides])
    task = hydra.utils.instantiate(cfg.task, cfg, _recursive_=False)
    return cfg, task


def make_batch(cfg, budget: int, source_hw: tuple[int, int], device: str, n: int | None = None):
    from onboard_vlm.data.collator import DualViewCollator
    from onboard_vlm.geometry import target_size

    h, w = target_size(*source_hw, budget)
    tokens = (h // 48) * (w // 48)
    n = n or max(1, int(cfg.tokens_per_batch) // tokens)  # the samplers' rule (onboard_vlm/data/samplers.py)
    g = torch.Generator().manual_seed(0)
    samples = [{"sample_id": str(i), "image": torch.randint(0, 256, (3, *source_hw), dtype=torch.uint8, generator=g),
                "batch_spec": ("full", budget, h, w)} for i in range(n)]
    batch = DualViewCollator(token_budgets=budget, train=True)(samples).to(device)
    return batch, (h, w), tokens


def trimmed(batch):
    """The same batch without padding patches (every image of a shape-exact batch has the same patch count)."""
    import dataclasses

    ti = batch.teacher_inputs
    valid = (ti.pixel_position_ids != -1).all(-1)
    p = int(valid.sum(1).max())
    if not bool(valid[:, :p].all()):
        raise RuntimeError("padding is not at the end of every sequence")
    ti2 = dataclasses.replace(ti, pixel_values=ti.pixel_values[:, :p].contiguous(), pixel_position_ids=ti.pixel_position_ids[:, :p].contiguous())
    return dataclasses.replace(batch, teacher_inputs=ti2)


def train_step(task, batch, opt, params, timer: Timer, device: str) -> None:
    timer.mark()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        t_out = task.teacher_outputs(batch)
        timer.mark()
        s_out = task.student_outputs(batch)
        loss, _ = task.compute_losses(task.adapter(s_out), t_out)
    timer.mark()
    loss.backward()
    timer.mark()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    timer.mark()


def step_flops(task, batch, opt, params, device: str) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    fc = FlopCounterMode(display=False)
    with fc:
        train_step(task, batch, opt, params, Timer(False), device)
    return float(fc.get_total_flops())


def time_steps(task, batch, opt, params, device: str, warmup: int, steps: int) -> list[float]:
    """Mean milliseconds of [teacher fwd, student fwd + loss, backward, optimizer] over ``steps`` steps."""
    for _ in range(warmup):
        train_step(task, batch, opt, params, Timer(device == "cuda"), device)
    parts = []
    for _ in range(steps):
        t = Timer(device == "cuda")
        train_step(task, batch, opt, params, t, device)
        parts.append(t.ms())
    return [sum(p[i] for p in parts) / len(parts) for i in range(4)]


def report(mean: list[float], n: float, flops: float) -> str:
    total = sum(mean)
    mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    return (f"step {total:8.1f} ms = teacher fwd {mean[0]:.1f} + student fwd+loss {mean[1]:.1f} + backward {mean[2]:.1f} + "
            f"optimizer {mean[3]:.1f} | {1000 * n / total:6.1f} img/s per GPU | {flops / total / 1e9:6.1f} TFLOP/s "
            f"({flops / 1e12:.1f} TFLOP/step) | peak {mem:.1f} GB")


def real_batches(args, cfg, task, opt, params, device: str) -> None:
    """The training data module itself (corpus, sampler, collator, workers): the time waiting for each batch and
    the GPU step on it, as in training but without Lightning / DDP."""
    from collections import Counter

    import hydra

    t0 = time.perf_counter()
    dm = hydra.utils.instantiate(cfg.data_module, _recursive_=False)
    dm.setup("fit")
    it = iter(dm.train_dataloader())
    say(f"  real batches: data module ready in {time.perf_counter() - t0:.0f} s ({dm.num_workers} workers)")
    waits, steps, imgs, shapes = [], [], 0, Counter()
    for i in range(args.warmup + 1 + args.real):  # the first batch also starts the workers
        t1 = time.perf_counter()
        b = next(it)
        wait = time.perf_counter() - t1
        b = b.to(device)
        t = Timer(device == "cuda")
        train_step(task, b, opt, params, t, device)
        ms = t.ms()
        if i > args.warmup:
            waits.append(1000 * wait)
            steps.append(ms)
            imgs += len(b)
            ti = b.teacher_inputs
            shapes[(len(b), tuple(ti.pixel_values.shape[1:2]), int((ti.pixel_position_ids != -1).all(-1).sum(1).max()))] += 1
    mean = [sum(s[i] for s in steps) / len(steps) for i in range(4)]
    w = sum(waits) / len(waits)
    say(f"  real batches ({len(steps)}): data wait {w:.0f} ms per batch (max {max(waits):.0f}) + "
        + report(mean, imgs / len(steps), float("nan")).replace("nan TFLOP/s (nan TFLOP/step) | ", "")
        + f" | with the wait: {1000 * imgs / len(steps) / (sum(mean) + w):.1f} img/s per GPU")
    say("  real batch (images, padded patches, valid patches): count  " + ", ".join(f"{k}: {v}" for k, v in shapes.most_common(8)))
    del it, dm


def sdpa_report(q, k, v, mask) -> None:
    """Attention alone at the training shape, forward + backward, per SDPA backend (with / without the mask)."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    flops = 4 * q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] * q.shape[3] * 3.5  # fwd (2 matmuls) + bwd (~2.5x)
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, name, None)
        if backend is None:
            continue
        for m, tag in ((None, "no mask"), (mask, "padding mask")):
            try:
                with sdpa_kernel([backend]):
                    for _ in range(2):
                        F.scaled_dot_product_attention(q, k, v, attn_mask=m).sum().backward()
                    torch.cuda.synchronize()
                    t = Timer(True)
                    t.mark()
                    for _ in range(3):
                        F.scaled_dot_product_attention(q, k, v, attn_mask=m).sum().backward()
                    t.mark()
                    ms = t.ms()[0] / 3
                say(f"  {name:<20} {tag:<13} {ms:8.1f} ms fwd+bwd per layer  {flops / ms / 1e9:7.1f} TFLOP/s")
            except Exception as e:  # noqa: BLE001 - a backend that does not support this input
                say(f"  {name:<20} {tag:<13} not available: {str(e).splitlines()[0][:90]}")
            q.grad = k.grad = v.grad = None


def record_sdpa_calls():
    """Wrap F.scaled_dot_product_attention to record what the model passes it (dtype, mask)."""
    import torch.nn.functional as F

    seen: list[str] = []
    orig = F.scaled_dot_product_attention

    def wrapped(q, k, v, attn_mask=None, *a, **kw):
        if len(seen) < 1:
            m = "None" if attn_mask is None else f"{tuple(attn_mask.shape)} {attn_mask.dtype}"
            seen.append(f"q {tuple(q.shape)} {q.dtype}, k {k.dtype}, v {v.dtype}, mask {m}, kwargs {sorted(kw)}")
        return orig(q, k, v, attn_mask, *a, **kw)

    F.scaled_dot_product_attention = wrapped
    return seen, lambda: setattr(F, "scaled_dot_product_attention", orig)


def profile_size(args, layers: int, width: int, device: str, first: bool) -> None:
    cfg, task = build(args.experiment, layers, width, args.overrides)
    task = task.to(device).train()
    _ = task.teacher  # loads and moves the teacher
    params = [p for p in task.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    batch, (h, w), tokens = make_batch(cfg, args.budget, args.source, device)
    n = len(batch)
    p_pad = batch.teacher_inputs.pixel_values.shape[1]
    say(f"=== student {layers} x {width} ({sum(p.numel() for p in task.student.parameters()) / 1e6:.1f}M params, "
        f"grad_checkpointing={cfg.student.get('grad_checkpointing')}) | {n} images of {h}x{w} px = {tokens} tokens, "
        f"{tokens * 9} patches, padded to {p_pad}")
    variants = [("padded (as trained)", batch), ("no padding", trimmed(batch))]
    if first:
        out = []
        for name, bt in variants:
            seen, restore = record_sdpa_calls()
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out.append(task.teacher_outputs(bt).tokens.float())
            restore()
            say(f"  attention call, {name}: {seen[0] if seen else 'scaled_dot_product_attention not called'}")
        a, b = out
        say(f"  teacher tokens padded vs unpadded: max |diff| {float((a - b).abs().max()):.3g}, cosine "
            f"{float(torch.nn.functional.cosine_similarity(a, b, dim=-1).min()):.6f} (min over tokens), shapes {tuple(a.shape)}")
        del out, a, b
    small, _, _ = make_batch(cfg, args.budget, args.source, device, n=min(4, n))  # FLOPs scale with the batch size
    small_variants = [small, trimmed(small)]
    for (name, bt), sb in zip(variants, small_variants):
        fl = step_flops(task, sb, opt, params, device) * n / len(sb) if args.flops else float("nan")
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        say(f"  {name:<20} " + report(time_steps(task, bt, opt, params, device, args.warmup, args.steps), n, fl))
    if args.real:
        real_batches(args, cfg, task, opt, params, device)
    if first and device == "cuda":
        ti = batch.teacher_inputs
        valid = (ti.pixel_position_ids != -1).all(-1)
        heads, hd = 12, 64
        for tag, N in (("padded", p_pad), ("no padding", tokens * 9)):
            q, k, v = (torch.randn(n, heads, N, hd, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
            mask = valid[:, None, None, :N].expand(n, 1, N, N).contiguous() if N == p_pad else None  # as transformers builds it
            say(f"  attention alone, {tag} ({n} x {heads} heads x {N} patches x {hd}):")
            sdpa_report(q, k, v, mask)
            del q, k, v
        if args.kernels:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(2):
                    train_step(task, batch, opt, params, Timer(True), device)
                torch.cuda.synchronize()
            for key in ("self_device_time_total", "self_cuda_time_total"):
                try:
                    say(prof.key_averages().table(sort_by=key, row_limit=18, max_name_column_width=70))
                    break
                except Exception:  # noqa: BLE001 - the key's name differs between torch versions
                    continue
    del task, opt, batch, variants
    if device == "cuda":
        torch.cuda.empty_cache()


def allreduce_report(world: int, numel: int) -> None:
    import torch.distributed as dist

    x = torch.ones(numel, device="cuda", dtype=torch.float32)
    for _ in range(3):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t = Timer(True)
    t.mark()
    for _ in range(5):
        dist.all_reduce(x)
    t.mark()
    ms = t.ms()[0] / 5
    gb = numel * 4 / 1e9
    say(f"all-reduce of {gb:.2f} GB (the 16 x 768 student's fp32 gradients) over {world} GPUs: {ms:.1f} ms, "
        f"bus bandwidth {2 * (world - 1) / world * gb / (ms / 1000):.0f} GB/s")


def main() -> None:
    global RANK
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="lit/base")
    p.add_argument("--sizes", default="16x768,8x768,8x384,2x256", help="student layers x width, split over the GPUs")
    p.add_argument("--budget", type=int, default=280)
    p.add_argument("--source", default="1080x1440", help="source image H x W (a 4:3 frame: 266 tokens at 280)")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--real", type=int, default=12, help="also time this many batches of the real training data (0 = off)")
    p.add_argument("--no-flops", dest="flops", action="store_false")
    p.add_argument("--no-kernels", dest="kernels", action="store_false")
    p.add_argument("overrides", nargs="*", help="Hydra overrides after --")
    a = p.parse_args()
    a.source = tuple(int(x) for x in a.source.lower().split("x"))
    rank, world, local = dist_setup(a.device)
    RANK = rank
    if a.device == "cuda":
        torch.cuda.set_device(local)
        say(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | CUDA {torch.version.cuda} | cuDNN "
            f"{torch.backends.cudnn.version()} | rank {rank} of {world}")
    torch.set_float32_matmul_precision("high")  # as run_distill.py
    if world > 1:
        allreduce_report(world, 150_000_000)
        import torch.distributed as dist

        dist.destroy_process_group()
    sizes = [tuple(int(x) for x in s.split("x")) for s in a.sizes.split(",")]
    mine = sizes[rank::world]
    for i, (L, D) in enumerate(mine):
        profile_size(a, L, D, a.device, first=(rank == 0 and i == 0))
    say("done")


if __name__ == "__main__":
    main()

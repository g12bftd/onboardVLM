"""E3 general-capability benchmarks through lmms-eval (pip install lmms-eval==0.7.4).

Registers ``onboard_gemma4`` (onboard_vlm.eval.lmms_eval_model.OnboardGemma4) and runs lmms-eval's own
CLI, so every lmms-eval flag works. Teacher and students use the same class:

    python run_lmms_eval.py --model onboard_gemma4 --model_args pretrained=google/gemma-4-E2B-it,max_soft_tokens=280 \\
        --tasks pope,mmbench_en_dev --batch_size 1 --log_samples --output_path outputs/lmms_eval/teacher_e2b
    python run_lmms_eval.py --model onboard_gemma4 \\
        --model_args pretrained=google/gemma-4-E2B-it,student_dir=outputs/students/embedding_gemma4_vit_l8_d384_e2b,max_soft_tokens=280 \\
        --tasks pope,mmbench_en_dev --batch_size 1 --log_samples --output_path outputs/lmms_eval/g4vit_l8_d384_e2b

Every visible GPU is used: with more than one, the script relaunches itself through ``accelerate launch``, one
process per GPU, each holding a full copy of the VLM on its own device and evaluating a share of the questions (lmms-eval
gathers them; the scores are those of a single-process run). ``ONBOARD_LMMS_PROCESSES=<n>`` caps the number of
processes; with one GPU (trajectory_eval.py gives each of its parallel jobs one) it runs in-process.

``scripts/eval_general.sh`` runs the full E3 suite for one model. Keep ``--log_samples``: per-sample
outputs are what ``scripts/aggregate_results.py`` uses for bootstrap CIs and paired tests.
"""

from __future__ import annotations


def _output_path(argv: list[str]) -> str | None:
    for i, a in enumerate(argv):
        if a == "--output_path" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--output_path="):
            return a.split("=", 1)[1]
    return None


def _gpus_visible() -> int:
    try:
        import torch

        return torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        return 0


def relaunch_command(argv: list[str], n_gpus: int, env: dict) -> list[str] | None:
    """Data parallelism over every visible GPU: lmms-eval run as one process per GPU (``accelerate launch``), each with
    a full copy of the VLM on its own device and a share of the questions. ``None`` = run in this process: one GPU,
    already inside a distributed launch, ``ONBOARD_LMMS_PROCESSES=1``, or listing tasks."""
    import os
    import socket
    import sys

    want = int(env.get("ONBOARD_LMMS_PROCESSES", n_gpus) or 1)
    if min(want, n_gpus) <= 1 or any(k in env for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE")):
        return None
    if any(a in ("list", "--help", "-h") for a in argv) or "--tasks" not in " ".join(argv):
        return None
    with socket.socket() as sock:  # a free port for the processes' rendezvous
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", str(min(want, n_gpus)),
            "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no", "--main_process_port", str(port),
            os.path.abspath(__file__), *argv]


def main() -> None:
    import glob
    import os
    import subprocess
    import sys
    import time

    cmd = relaunch_command(sys.argv[1:], _gpus_visible(), dict(os.environ))
    if cmd is not None:
        print(f"[run_lmms_eval] data parallel over {cmd[cmd.index('--num_processes') + 1]} GPUs: one process per GPU", flush=True)
        sys.exit(subprocess.run(cmd).returncode)

    from lmms_eval.__main__ import cli_evaluate
    from lmms_eval.models import MODEL_REGISTRY_V2
    from lmms_eval.models.registry_v2 import ModelManifest

    MODEL_REGISTRY_V2.register_manifest(
        ModelManifest(model_id="onboard_gemma4", simple_class_path="onboard_vlm.eval.lmms_eval_model.OnboardGemma4"), overwrite=True
    )
    out, t0 = _output_path(sys.argv[1:]), time.time()
    cli_evaluate()
    # lmms-eval logs an evaluation error and still exits 0: without a results file written by this run, fail
    # (rank 0 writes the results under data parallelism; the other processes have nothing to check)
    rank0 = int(os.environ.get("RANK", "0")) == 0
    if rank0 and out and "--tasks" in " ".join(sys.argv) and not any(p for p in sys.argv if p in ("list", "--help", "-h")):
        new = [p for p in glob.glob(os.path.join(out, "**", "*_results.json"), recursive=True) if os.path.getmtime(p) >= t0 - 1]
        if not new:
            sys.exit(f"[run_lmms_eval] lmms-eval wrote no results under {out}: the evaluation failed (see the ERROR above)")


if __name__ == "__main__":
    main()

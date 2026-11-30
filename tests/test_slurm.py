"""Study launcher and node packing: four one-GPU training runs per node job, longest runs together."""

import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(tmp_path):
    return {**os.environ, "ONBOARD_VLM_ROOT": str(tmp_path), "ONBOARD_VLM_OUT": str(tmp_path / "out"),
            "SLURM_LOG_DIR": str(tmp_path / "logs"), "CONDA_BASE": "/nonexistent", "PATH": "/usr/bin:/bin"}


def test_grid_is_packed_four_runs_per_node_longest_first(tmp_path):
    out = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), "--account", "x", "--study", "grid",
                          "--seeds", "0", "--dry-run", "--", "allow_missing_sources=true"],
                         capture_output=True, text=True, env=_env(tmp_path), check=True).stderr
    packs = [ln.split(": ", 1)[1].split() for ln in out.splitlines() if "submit   ovlm-pack-" in ln]
    assert len(packs) == 5 and all(len(p) == 4 for p in packs)
    cost = [[int(a) * int(b) for a, b in (re.search(r"_L(\d+)_D(\d+)_", r).groups() for r in p)] for p in packs]
    flat = [c for p in cost for c in p]
    assert flat == sorted(flat, reverse=True) and packs[0][0].startswith("lit_e2b_it_full280_mse_mx0.0_lr0.001_L16_D768")
    evals = [ln for ln in out.splitlines() if "submit   eval-" in ln]
    assert len(evals) == 20 and all(" after <ovlm-pack-" in ln for ln in evals)  # each evaluation waits for its node job
    assert not (tmp_path / "logs" / "packs").exists()  # a dry run writes nothing


def test_pack_job_runs_one_process_per_gpu_and_fails_if_any_fails(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/bin/bash\n[ "$1" = "-L" ] && { for i in 0 1 2 3; do echo "GPU $i"; done; exit 0; }\necho 00000009:01:00.0\n')
    (bin_ / "nvidia-smi").chmod(0o755)
    conda = tmp_path / "conda" / "etc" / "profile.d"
    conda.mkdir(parents=True)
    (conda / "conda.sh").write_text("conda() { :; }\n")
    probe = tmp_path / "probe.py"
    probe.write_text("import os, sys\nprint('GPU', os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:])\nsys.exit(3 if 'fail' in sys.argv else 0)\n")
    spec = tmp_path / "spec.txt"
    spec.write_text(f"runA {probe} seed=0 a=1\nrunB {probe} seed=1\nrunC {probe} fail\n")
    env = {**_env(tmp_path), "PATH": f"{bin_}:{os.environ['PATH']}", "CONDA_BASE": str(tmp_path / "conda"), "ONBOARD_VLM_CODE": ROOT,
           "SLURM_JOB_ID": "42"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "run_pack.sbatch"), str(spec)], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAILED runC (exit 3)" in r.stdout and "done   runA" in r.stdout
    logs = {p.name: p.read_text().strip() for p in (tmp_path / "logs" / "slurm").glob("*-42.out")}
    assert logs == {"runA-42.out": "GPU 0 ['seed=0', 'a=1']", "runB-42.out": "GPU 1 ['seed=1']", "runC-42.out": "GPU 2 ['fail']"}

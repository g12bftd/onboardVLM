"""Distillation without backpropagation (onboard_vlm/distill/zeroth_order.py): MeZO's SPSA estimator, the closed-form
ridge head, both inside the distillation task, and their plumbing (launcher studies, summaries, checks)."""

import csv
import json
import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from onboard_vlm.distill.zeroth_order import SPSA, RidgeStats, fit_ridge, lm_risk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [nn.Parameter(torch.randn(5, 3, generator=g)), nn.Parameter(torch.randn(7, generator=g))]


def test_spsa_directions_are_a_function_of_seed_and_step():
    ps = _params()
    a, b = SPSA(ps, seed=3), SPSA(ps, seed=3)
    for x, y in zip(a.directions(11), b.directions(11)):
        assert x[0] is y[0] and torch.equal(x[1], y[1])
    z11 = [z for _, z in a.directions(11)]
    assert not torch.equal(z11[0], next(a.directions(12))[1]) and not torch.equal(z11[0], next(SPSA(ps, seed=4).directions(11))[1])
    assert [z.shape for z in z11] == [p.shape for p in ps]


def test_spsa_perturbations_cancel_and_the_estimate_is_g_z():
    ps = _params()
    before = [p.detach().clone() for p in ps]
    s = SPSA(ps, eps=1e-3, seed=0)
    s.perturb(5, +1.0)
    plus = [p.detach().clone() for p in ps]
    s.perturb(5, -2.0)
    minus = [p.detach().clone() for p in ps]
    s.perturb(5, +1.0)
    z = [z for _, z in s.directions(5)]
    for p, b, pl, mi, zz in zip(ps, before, plus, minus, z):
        torch.testing.assert_close(pl, b + 1e-3 * zz)
        torch.testing.assert_close(mi, b - 1e-3 * zz)
        assert (p.detach() - b).abs().max() < 1e-6  # back where it was (fp32 rounding of +eps z - 2 eps z + eps z)
    s.set_grad(5, 0.25)
    for p, zz in zip(ps, z):
        assert torch.equal(p.grad, 0.25 * zz)


def test_spsa_estimates_the_gradient():
    """E[g z] = grad L for a quadratic (exact central difference): the mean over many directions approaches it."""
    w = nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
    a = torch.tensor([3.0, 1.0, -1.0])
    loss = lambda: float(((w * a) ** 2).sum() / 2)  # noqa: E731
    s, est = SPSA([w], eps=1e-2, seed=0), torch.zeros(3)
    n = 4000
    for t in range(n):
        s.perturb(t, 1.0)
        lp = loss()
        s.perturb(t, -2.0)
        lm = loss()
        s.perturb(t, 1.0)
        s.set_grad(t, (lp - lm) / (2 * s.eps))
        est += w.grad / n
    torch.testing.assert_close(est, (w * a * a).detach(), atol=0.6, rtol=0.0)  # ~ |grad| sqrt(d / n)


def _stats(x, y, parts):
    st = RidgeStats(x.shape[1], y.shape[1])
    for i in range(len(x)):
        st.add(x[i : i + 1], y[i : i + 1], part=parts[i])
    return st


def test_lm_risk_is_the_mean_lm_squared_error():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(50, 4, generator=g, dtype=torch.float64), torch.randn(50, 6, generator=g, dtype=torch.float64)
    p, wt = torch.randn(9, 6, generator=g, dtype=torch.float64), torch.randn(4, 6, generator=g, dtype=torch.float64)
    direct = float((((x @ wt - y) @ p.T) ** 2).mean())
    assert lm_risk(wt, x.T @ x, x.T @ y, y.T @ y, 50, p.T @ p / 9) == pytest.approx(direct, rel=1e-10)


def test_fit_ridge_is_the_closed_form_and_cross_validates():
    g = torch.Generator().manual_seed(0)
    n, d, o = 400, 6, 5
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    w_true = torch.randn(d, o, generator=g, dtype=torch.float64)
    y = x @ w_true + 0.01 * torch.randn(n, o, generator=g, dtype=torch.float64)
    st = _stats(x, y, [i % 2 for i in range(n)])
    proj = torch.randn(8, o, generator=g, dtype=torch.float64)
    alphas = (1e-6, 1e-3, 1e-1, 1e1)
    wt, rep = fit_ridge(st, proj, init_wt=torch.zeros(d, o, dtype=torch.float64), alphas=alphas)
    lam = rep["alpha"] * float(torch.trace(x.T @ x)) / d
    torch.testing.assert_close(wt, torch.linalg.solve(x.T @ x + lam * torch.eye(d, dtype=torch.float64), x.T @ y))
    assert rep["alpha"] == 1e-6 and rep["alpha_at_grid_edge"] and rep["tokens"] == n and rep["tokens_per_half"] == [n // 2, n // 2]
    assert rep["fit_lm_mse"] < 1e-3 * rep["init_lm_mse"]
    # few, noisy samples: shrinkage wins inside the grid
    x2 = torch.randn(12, d, generator=g, dtype=torch.float64)
    y2 = x2 @ (0.05 * w_true) + torch.randn(12, o, generator=g, dtype=torch.float64)
    _, rep2 = fit_ridge(_stats(x2, y2, [i % 2 for i in range(12)]), proj, alphas=alphas)
    assert rep2["alpha"] > 1e-6 and rep2["cv_lm_mse"][rep2["alphas"].index(rep2["alpha"])] == min(rep2["cv_lm_mse"])
    with pytest.raises(RuntimeError, match="empty"):
        fit_ridge(_stats(x, y, [0] * n), proj)


def test_ridge_stats_stay_fp64():
    st = RidgeStats(3, 2).to(torch.bfloat16)
    assert st.xx.dtype == st.n.dtype == torch.float64
    with pytest.raises(ValueError, match="targets"):
        st.add(torch.ones(4, 3), torch.ones(5, 2), 0)


# -- inside the distillation task ------------------------------------------------------------------------------
TINY = {"vision_hidden": 48, "vision_layers": 3}
STUDENT = {"name": "gemma4_shrink", "num_hidden_layers": 2, "hidden_size": 24, "tiny": TINY, "init": "teacher", "out_dim": 48}


def _task(method, **opt):
    from onboard_vlm.tasks import EmbeddingDistillationTask

    hp = {"teacher": {"name": "gemma4", "tiny": TINY, "dtype": "float32"}, "student": STUDENT, "seed": 0,
          "criterion": [{"name": "token_feature", "metric": "mse", "normalize": "none"}], "layer_map": {}, "cache_root": None}
    return EmbeddingDistillationTask(hp, optimizer={"lr": 1e-3, "weight_decay": 0.0, "method": method, **opt})


def _fit(task, steps):
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader

    from onboard_vlm.data.collator import DualViewCollator
    from onboard_vlm.data.datasets import SyntheticVQADataset

    dl = DataLoader(SyntheticVQADataset(4 * steps), batch_size=4, collate_fn=DualViewCollator([70], train=True))
    tr = pl.Trainer(max_steps=steps, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                    enable_model_summary=False, num_sanity_val_steps=0)
    tr.fit(task, dl)
    return tr


@pytest.mark.parametrize("zo_params", ["all", "norms_head"])
def test_mezo_trains_only_its_parameters(zo_params):
    torch.manual_seed(0)
    task = _task("mezo", name="sgd", lr=1e-2, zo_params=zo_params)
    before = {n: p.detach().clone() for n, p in task.student.named_parameters()}
    _fit(task, 3)
    changed = {n for n, p in task.student.named_parameters() if not torch.equal(before[n], p.detach())}
    assert task.spsa is not None and changed
    if zo_params == "norms_head":
        assert changed <= {n for n in before if "norm" in n.lower() or n.startswith("head.")} and "head.weight" in changed
    else:
        assert any("mlp" in n for n in changed)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in task.student.parameters())


def test_mezo_step_is_the_spsa_update():
    """One MeZO step = theta - lr * g * z with g from the two losses on the batch (no backward pass)."""
    torch.manual_seed(0)
    task = _task("mezo", name="sgd", lr=0.5, zo_params="norms_head")
    seen = {}
    orig = task._losses_no_grad

    def spy(batch, t_out):
        out = orig(batch, t_out)
        seen.setdefault("losses", []).append(float(out[0]))
        assert not torch.is_grad_enabled()
        return out

    task._losses_no_grad = spy
    params = task.trainable_parameters()
    before = [p.detach().clone() for p in params]
    _fit(task, 1)
    lp, lm = seen["losses"]
    g = (lp - lm) / (2 * task.spsa.eps)
    lr_step0 = task.trainer.lr_scheduler_configs[0].scheduler.lr_lambdas[0](0) * 0.5  # the schedule's learning rate at step 0
    for p, b, (_, z) in zip(params, before, task.spsa.directions(0)):
        torch.testing.assert_close(p.detach(), b - lr_step0 * g * z, rtol=0, atol=1e-6)


def test_ridge_head_fits_the_teacher_in_closed_form(tmp_path):
    torch.manual_seed(0)
    task = _task("ridge_head", ridge_alphas=[1e-6, 1e-3, 1e-1])
    before = {n: p.detach().clone() for n, p in task.student.named_parameters()}
    _fit(task, 4)
    rep = task.ridge_report
    assert rep is not None and rep["step"] == 3 and min(rep["tokens_per_half"]) > 0 and rep["fit_lm_mse"] <= rep["init_lm_mse"]
    changed = {n for n, p in task.student.named_parameters() if not torch.equal(before[n], p.detach())}
    assert changed == {"head.weight"}  # the encoder is the teacher-derived one, untouched
    # the fitted head is the closed form of the accumulated statistics
    st = task.ridge_stats
    xx, xy = st.xx.sum(0), st.xy.sum(0)
    lam = rep["alpha"] * torch.trace(xx) / xx.shape[0]
    want = torch.linalg.solve(xx + lam * torch.eye(xx.shape[0], dtype=xx.dtype), xy).T
    torch.testing.assert_close(task.student.head.weight.detach().double(), want, rtol=1e-5, atol=1e-6)
    task.export(str(tmp_path / "e"))
    assert json.load(open(tmp_path / "e" / "ridge_head.json"))["alpha"] == rep["alpha"]


def test_methods_reject_what_they_cannot_train():
    with pytest.raises(ValueError, match="method"):
        _task("adam_zo")
    with pytest.raises(ValueError, match="zo_params"):
        _task("mezo", zo_params="some")
    from onboard_vlm.tasks import EmbeddingDistillationTask

    hp = {"teacher": {"name": "gemma4", "tiny": TINY, "dtype": "float32"}, "student": {**STUDENT, "hidden_size": 48},
          "criterion": [{"name": "token_feature", "metric": "mse", "normalize": "none"}], "layer_map": {}, "cache_root": None}
    with pytest.raises(ValueError, match="linear output head"):
        EmbeddingDistillationTask(hp, optimizer={"method": "ridge_head"})


# -- plumbing ---------------------------------------------------------------------------------------------
def _launch(*args):
    env = {**os.environ, "ONBOARD_VLM_ROOT": "/tmp/ovlm-test", "ONBOARD_VLM_OUT": "/tmp/ovlm-test/out", "USER": "test"}
    return subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), *args], capture_output=True, text=True, env=env)


def test_zo_studies_list_their_runs():
    r = _launch("--study", "zo_lr", "--seeds", "0", "--list")
    names = [line.split("|")[0] for line in r.stdout.splitlines()]
    assert r.returncode == 0 and len(names) == 10 and sum(n.endswith("-mezo") for n in names) == 5
    assert "lit_e2b_it_full280_mse_mx0.0_lr0.00001_L8_D384_x1-none-mezonh" in names
    r = _launch("--study", "zo", "--zo-lr", "0.0001", "--zo-lr-nh", "0.001", "--list")
    rows = dict(line.split("|", 1) for line in r.stdout.splitlines())
    assert r.returncode == 0 and len(rows) == 12
    assert "task.optimizer.lr=0.001 " in rows["lit_e2b_it_full280_mse_mx0.0_lr0.001_L4_D256_x1-none-mezonh"]
    assert "+task.optimizer.method=ridge_head" in rows["lit_e2b_it_full280_mse_mx0.0_lr0.001_L4_D256_x1-none-ridge"]
    assert "method" not in rows["lit_e2b_it_full280_mse_mx0.0_lr0.001_L4_D256_x1-none"]  # backpropagation: the grid's run
    assert all("gradient_clip_val=null" in v for k, v in rows.items() if k.endswith(("-mezo", "-mezonh", "-ridge")))
    r = _launch("--study", "zo_lr", "--dry-run")  # one seed by default, and never evaluated on benchmarks (chosen on val)
    assert "10 to submit" in r.stderr and "evaluation (run x VLM): 0 done, 0 queued, 0 to submit" in r.stderr and "ovlm-eval-zo_lr" not in r.stderr
    assert "needs --zo-lr" in _launch("--study", "zo", "--list").stderr
    assert "width below 768" in _launch("--study", "zo", "--zo-lr", "0.0001", "--sizes", "16x768", "--list").stderr


def test_zo_runs_are_compared_with_the_backprop_recipe(tmp_path):
    """A MeZO run may differ from its size's backpropagation run in the method's own settings only."""
    out = tmp_path / "out"
    ref = "lit_e2b_it_full280_mse_mx0.0_lr0.001_L4_D256_x1-none_s0"
    d = out / "hydra" / "distill" / ref / ".hydra"
    d.mkdir(parents=True)
    (d / "overrides.yaml").write_text("- +experiment=lit/base\n- teacher=gemma4_e2b\n- input=full280\n- objective=mse\n- data_module.collator.mixup_alpha=0.0\n"
                                      "- task.optimizer.lr=0.001\n- student.num_hidden_layers=4\n- student.hidden_size=256\n- student.share_every=1\n"
                                      "- student.share_transform=none\n- seed=0\n")
    env = {**os.environ, "ONBOARD_VLM_ROOT": str(tmp_path), "ONBOARD_VLM_OUT": str(out), "USER": "test"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), "--study", "zo", "--zo-lr", "0.0001",
                        "--sizes", "4x256", "--seeds", "0", "--dry-run"], capture_output=True, text=True, env=env)
    assert "RECIPE" not in r.stderr, r.stderr
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), "--study", "zo", "--zo-lr", "0.0001",
                        "--sizes", "4x256", "--seeds", "0", "--dry-run", "--", "data_module.collator.mixup_alpha=1.0"], capture_output=True, text=True, env=env)
    assert "RECIPE" in r.stderr and "mixup_alpha" in r.stderr


def _metrics(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["step", "epoch", "val/fid_lm_cos", "val/total", "train/total"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def test_val_summary_picks_the_validation_best_learning_rate(tmp_path):
    out = tmp_path / "out"
    finals = {"0.01": float("nan"), "0.001": 0.80, "0.0001": 0.90, "0.00001": 0.85}
    for lr, v in finals.items():
        for var, shift in (("-mezo", 0.0), ("-mezonh", -0.2 if lr != "0.001" else 0.1)):
            run = f"lit_e2b_it_full280_mse_mx0.0_lr{lr}_L8_D384_x1-none{var}_s0"
            _metrics(out / "logs" / "onboard_vlm" / run / "metrics.csv",
                     [{"step": 0, "val/fid_lm_cos": 0.5, "val/total": 1.0}, {"step": 10, "train/total": 0.9},
                      {"step": 50, "val/fid_lm_cos": v + shift - 0.05, "val/total": 0.5},
                      {"step": 100, "val/fid_lm_cos": 0.1, "val/total": 0.4},  # interrupted here: re-validated after the resume
                      {"step": 100, "val/fid_lm_cos": v + shift, "val/total": 0.3},
                      {"step": 100, "val/fid_lm_cos": 0.99, "val/total": 0.0}])  # the final validation of the best checkpoint
    j = tmp_path / "s.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "val_summary.py"), "--root", str(out), "--runs", "*-mezo", "*-mezonh",
                        "--json", str(j)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = json.load(open(j))
    mezo = s["lit_e2b_it_full280_mse_mx0.0_lr*_L8_D384_x1-none-mezo"]
    assert mezo["best_lr"] == "0.0001" and not mezo["at_grid_edge"]
    assert s["lit_e2b_it_full280_mse_mx0.0_lr*_L8_D384_x1-none-mezonh"]["best_lr"] == "0.001"
    run = next(x for x in mezo["runs"] if x["lr_text"] == "0.0001")
    assert run["val/fid_lm_cos"]["final"] == pytest.approx(0.90) and run["val/fid_lm_cos"]["step0"] == 0.5
    assert "--zo-lr 0.0001 --zo-lr-nh 0.001" in r.stdout and "NON-FINITE" in r.stdout


def test_check_study_zo(tmp_path):
    from safetensors.torch import save_file

    out = tmp_path / "out"
    pre = "lit_e2b_it_full280_mse_mx0.0_lr0.001_L4_D256_x1-none"
    runs = {"": pre, "-mezo": pre.replace("_lr0.001_", "_lr0.0001_") + "-mezo", "-mezonh": pre.replace("_lr0.001_", "_lr0.0001_") + "-mezonh",
            "-ridge": pre + "-ridge"}
    import yaml

    for var, name in runs.items():
        r = f"{name}_s0"
        for step in ("step_00000000", "step_00000100"):
            d = out / "trajectories" / r / step
            d.mkdir(parents=True)
            save_file({"w": torch.ones(2) * (step == "step_00000100") * (1 + len(var))}, str(d / "student.safetensors"))
        if var == "-ridge":
            json.dump({"alpha": 1e-4, "alphas": [1e-8, 1.0], "alpha_at_grid_edge": False, "tokens_per_half": [5, 5], "fit_lm_mse": 0.1,
                       "init_lm_mse": 0.5}, open(out / "trajectories" / r / "step_00000100" / "ridge_head.json", "w"))
        (out / "students" / r).mkdir(parents=True)
        (out / "students" / r / "student.safetensors").write_bytes(b"x")
        opt = {"lr": 0.0001 if "mezo" in var else 0.001, **({"method": "mezo", "name": "sgd", "zo_params": "norms_head" if var == "-mezonh" else "all"}
               if "mezo" in var else {"method": "ridge_head"} if var == "-ridge" else {})}
        cfg = {"seed": 0, "experiment_name": name, "task": {"optimizer": opt}, "trainer": {"gradient_clip_val": None if var else 1.0}}
        h = out / "hydra" / "distill" / r / ".hydra"
        h.mkdir(parents=True)
        yaml.safe_dump(cfg, open(h / "config.yaml", "w"))
    # the zo_lr study's validation curves: 0.0001 best for both variants
    for lr, v in (("0.001", 0.7), ("0.0001", 0.9), ("0.00001", 0.8)):
        for var in ("-mezo", "-mezonh"):
            _metrics(out / "logs" / "onboard_vlm" / f"lit_e2b_it_full280_mse_mx0.0_lr{lr}_L8_D384_x1-none{var}_s0" / "metrics.csv",
                     [{"step": 0, "val/fid_lm_cos": 0.5}, {"step": 100, "val/fid_lm_cos": v}])
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--study", "zo", "--sizes", "4x256", "--seeds", "0",
           "--zo-lr", "0.0001", "--tasks", "textvqa_val"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    assert sum(line.startswith("PASS  lr") for line in lines) == 2, r.stdout
    assert sum(line.startswith("PASS  step 0") for line in lines) == 3 and sum(line.startswith("PASS  recipe") for line in lines) == 3
    assert any(line.startswith("PASS  ridge") for line in lines) and any(line.startswith("FAIL  complete") for line in lines)  # no benchmark results
    r = subprocess.run([*cmd[:-4], "--zo-lr", "0.001", "--tasks", "textvqa_val"], capture_output=True, text=True)
    assert "FAIL  lr" in r.stdout and "not the 0.001" in r.stdout

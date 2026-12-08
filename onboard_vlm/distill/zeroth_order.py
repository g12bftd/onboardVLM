"""Distillation without backpropagation (``task.optimizer.method``): MeZO and a closed-form ridge head.

``mezo``: zeroth-order SGD (Malladi et al., "Fine-Tuning Language Models with Just Forward Passes", NeurIPS 2023).
Every step draws one direction ``z ~ N(0, I)`` over the trained parameters (from a seed: ``z`` is regenerated, never
stored), evaluates the loss at ``theta + eps z`` and ``theta - eps z`` on the same batch (the teacher's targets once), and
steps along ``z`` with the projected gradient ``g = (L+ - L-) / (2 eps)``: ``theta <- theta - lr g z`` (SPSA, Spall 1992).
Two forward passes of the student per step, no backward pass and no activation memory beyond inference. ``E[g z]`` is the
gradient of the loss smoothed at scale ``eps``; its variance grows with the number of trained parameters, hence
``zo_params: norms_head`` (RMSNorm scales and the output head only) next to ``all``.

``ridge_head``: the encoder is kept as initialised (from the teacher) and only the student's linear output head is fitted,
in closed form, to the teacher's tokens: one pass over the training stream accumulates ``X^T X``, ``X^T Y`` and
``Y^T Y`` (fp64; ``X`` the head's inputs, ``Y`` the teacher's tokens after embed_vision's scale-free RMSNorm), then

    W = argmin_W  sum_i ||P (W x_i - y_i)||^2 + lambda ||P W||^2   =   (X^T X + lambda I)^-1 X^T Y

with ``P`` embed_vision's projection: the LM-input-space squared error that the ``mse`` objective measures (up to the
RMSNorm of the student's own tokens). ``lambda = alpha tr(X^T X) / D``, ``alpha`` chosen by two-fold cross-validation on
the two halves of the stream (even / odd steps), then the head is refitted on both.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

import torch
from torch import nn

RIDGE_ALPHAS: tuple[float, ...] = tuple(10.0**k for k in range(-8, 1))  # relative to tr(X^T X) / D
METHODS = ("backprop", "mezo", "ridge_head")


class SPSA:
    """MeZO's in-place two-point estimator over ``params``. The direction of step ``t`` is a function of
    ``(seed, t)`` only: identical on every rank and after a resume."""

    def __init__(self, params: Iterable[nn.Parameter], eps: float = 1e-3, seed: int = 0):
        self.params = list(params)
        if not self.params:
            raise ValueError("SPSA needs at least one parameter")
        self.eps, self.seed = float(eps), int(seed)

    def step_seed(self, step: int) -> int:
        return (self.seed * 1_000_003 + int(step) * 7_919 + 17) % (2**63 - 1)

    def directions(self, step: int) -> Iterator[tuple[nn.Parameter, torch.Tensor]]:
        """``(p, z_p)`` for every parameter, in a fixed order, from one generator per device seeded by the step."""
        gens: dict[torch.device, torch.Generator] = {}
        for p in self.params:
            g = gens.get(p.device)
            if g is None:
                g = gens[p.device] = torch.Generator(device=p.device)
                g.manual_seed(self.step_seed(step))
            yield p, torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)

    @torch.no_grad()
    def perturb(self, step: int, scale: float) -> None:
        """``theta <- theta + scale * eps * z`` (scale +1, -2, +1: the two evaluations, then back)."""
        for p, z in self.directions(step):
            p.add_(z, alpha=scale * self.eps)

    @torch.no_grad()
    def set_grad(self, step: int, projected_grad: float) -> None:
        """``p.grad = g z``: the estimate, for an ordinary optimizer step (SGD: exactly MeZO's update)."""
        for p, z in self.directions(step):
            p.grad = z.mul_(projected_grad)


class RidgeStats(nn.Module):
    """Sufficient statistics of the head's least-squares problem, in two halves (persistent buffers: checkpointed)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        f64 = torch.float64
        self.register_buffer("xx", torch.zeros(2, d_in, d_in, dtype=f64))
        self.register_buffer("xy", torch.zeros(2, d_in, d_out, dtype=f64))
        self.register_buffer("yy", torch.zeros(2, d_out, d_out, dtype=f64))
        self.register_buffer("n", torch.zeros(2, dtype=f64))

    def _apply(self, fn, recurse=True):  # dtype casts (precision plugins, .half()) keep fp64: only devices move
        probe = fn(torch.zeros((), dtype=torch.float64, device=self.xx.device))
        return super()._apply(lambda t: t.to(probe.device), recurse)

    @torch.no_grad()
    def add(self, x: torch.Tensor, y: torch.Tensor, part: int) -> None:
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{x.shape[0]} head inputs vs {y.shape[0]} targets")
        x, y = x.double(), y.double()
        self.xx[part] += x.T @ x
        self.xy[part] += x.T @ y
        self.yy[part] += y.T @ y
        self.n[part] += x.shape[0]


def _solve(xx: torch.Tensor, xy: torch.Tensor, alpha: float) -> torch.Tensor:
    lam = alpha * torch.trace(xx) / xx.shape[0]
    return torch.linalg.solve(xx + lam * torch.eye(xx.shape[0], dtype=xx.dtype, device=xx.device), xy)  # [D, O] = W^T


def lm_risk(wt: torch.Tensor, xx: torch.Tensor, xy: torch.Tensor, yy: torch.Tensor, n: torch.Tensor | float, metric: torch.Tensor) -> float:
    """Mean over tokens and LM dimensions of ``||P (W x - y)||^2``, exactly, from the statistics (``metric = P^T P / d_lm``):
    ``tr(metric (W XX W^T - W XY - XY^T W^T + YY)) / n`` (``wt = W^T``; every matrix symmetric but ``XY``)."""
    return float((metric * (wt.T @ xx @ wt - wt.T @ xy - xy.T @ wt + yy)).sum() / n)


def fit_ridge(stats: RidgeStats, proj: torch.Tensor, init_wt: torch.Tensor | None = None,
              alphas: Sequence[float] = RIDGE_ALPHAS) -> tuple[torch.Tensor, dict]:
    """Two-fold cross-validated ridge head in the LM metric of ``proj`` (embed_vision's ``[d_lm, O]`` projection).
    Returns ``W^T [D, O]`` fitted on both halves and a report (risks per alpha, the chosen one, the initial head's)."""
    if (stats.n == 0).any():
        raise RuntimeError(f"ridge head: a half of the stream is empty (tokens per half {stats.n.tolist()})")
    p = proj.double().to(stats.xx.device)
    metric = (p.T @ p) / p.shape[0]  # mean over the d_lm LM dimensions
    risk = lambda wt, k: lm_risk(wt, stats.xx[k], stats.xy[k], stats.yy[k], stats.n[k], metric)  # noqa: E731
    cv = {}
    for a in alphas:
        cv[float(a)] = 0.5 * (risk(_solve(stats.xx[0], stats.xy[0], a), 1) + risk(_solve(stats.xx[1], stats.xy[1], a), 0))
    best = min(cv, key=cv.get)
    xx, xy, yy, n = stats.xx.sum(0), stats.xy.sum(0), stats.yy.sum(0), stats.n.sum()
    wt = _solve(xx, xy, best)
    whole = lambda w: lm_risk(w, xx, xy, yy, n, metric)  # noqa: E731
    report = {"alphas": list(cv), "cv_lm_mse": list(cv.values()), "alpha": best, "lambda": float(best * torch.trace(xx) / xx.shape[0]),
              "alpha_at_grid_edge": best in (min(cv), max(cv)), "tokens": int(n), "tokens_per_half": [int(v) for v in stats.n.tolist()],
              "fit_lm_mse": whole(wt), "target": "teacher tokens after embed_vision's scale-free RMSNorm; LM metric P^T P / d_lm"}
    if init_wt is not None:
        report["init_lm_mse"] = whole(init_wt.double().to(xx.device))
    return wt, report

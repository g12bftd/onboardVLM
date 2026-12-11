"""Distillation type 1 - feature distillation in the vision-token space.

The student's ``[N, 768]`` tokens (and optionally mapped intermediate layers and per-image token
relations) are matched to the original Gemma 4 vision tower's outputs. Only the vision tower of
the teacher is kept in memory; targets can also come from the offline teacher cache.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from onboard_vlm.distill.adapter import DistillationAdapter
from onboard_vlm.distill.fidelity import fidelity_metrics
from onboard_vlm.distill.losses import CompositeLoss, TokenFeatureLoss
from onboard_vlm.interfaces import DistillBatch, StudentVisionOutput, TeacherVisionOutput
from onboard_vlm.tasks.base_task import BaseDistillationTask, log, teacher_vision_dim
from onboard_vlm.utils.config import to_plain
from onboard_vlm.utils.logging import describe_module, stage


def auto_layer_map(student, points: int = 3, teacher_layers: int = 16) -> dict[int, int]:
    """``layer_map: auto``: ``points`` student layers spread over its depth (the last one included), each
    matched to the teacher layer it corresponds to in depth (``student.depth_layers``, gemma4_shrink: the layer it was
    initialised from, or for a looped student the proportional depth) or the one at the same relative depth."""
    n = len(getattr(student, "layer_dims", {}) or {})
    if n == 0:
        return {}
    picks = sorted({max(0, round(k * n / points) - 1) for k in range(1, points + 1)})
    src = getattr(student, "depth_layers", None) or [round((j + 1) * teacher_layers / n) - 1 for j in range(n)]
    return {j: int(src[j]) for j in picks}


class FeatureDistillationTask(BaseDistillationTask):
    """Student vision tokens <- original Gemma 4 vision-tower tokens.

    Reads from ``hparams``: ``student``, ``teacher``, ``criterion`` (list of weighted terms),
    ``layer_map`` (``{student_layer: teacher_layer}``) and ``cache_root`` (optional).

    Args:
        adapter: kwargs of :class:`DistillationAdapter` (training-only projection heads).
    """

    distillation_type = "feature"

    def __init__(self, hparams: Any, adapter: Mapping[str, Any] | None = None, optimizer: Mapping[str, Any] | None = None, scheduler: Mapping[str, Any] | None = None):
        super().__init__(hparams, optimizer, scheduler)
        self.student = self.build_student()
        lm = self.cfg.get("layer_map")
        self.layer_map = auto_layer_map(self.student) if lm == "auto" else {int(k): int(v) for k, v in (lm or {}).items()}
        with stage("Building distillation heads and criterion", log):
            dim = teacher_vision_dim(self.cfg["teacher"])
            self.adapter = DistillationAdapter.from_dims(self.student, dim, self.layer_map, **(to_plain(adapter) or {}))
            self.criterion = self.build_criterion()
            log.info("     teacher vision width %d | layer_map %s | adapter %s", dim, self.layer_map or "{} (final tokens only)", describe_module(self.adapter) if any(True for _ in self.adapter.parameters()) else "identity")
            log.info("     criterion: %s", self.criterion.describe())
        self.cos_metric = TokenFeatureLoss(metric="cosine")
        self.uses_cache = bool(self.cfg.get("cache_root"))
        self.ridge_report: dict | None = None
        if self.method != "backprop" and any(True for _ in self.adapter.parameters()):
            raise ValueError(f"method {self.method}: the student's own output is distilled; training-only heads (adapter) are not supported")
        if self.method == "ridge_head":
            from onboard_vlm.distill.zeroth_order import RidgeStats

            head = self.ridge_head()
            self.ridge_stats = RidgeStats(head.in_features, head.out_features)  # checkpointed with the task
            log.info("     ridge head: %d x %d output head fitted in closed form after one pass (alphas %s)", head.out_features,
                     head.in_features, ", ".join(f"{a:g}" for a in self.ridge_alphas))

    # -- training without backpropagation (onboard_vlm/distill/zeroth_order.py) ----------------------
    def ridge_head(self) -> nn.Linear:
        head = getattr(self.student, "head", None)
        if not isinstance(head, nn.Linear) or head.bias is not None:
            raise ValueError(f"method ridge_head needs a student with a bias-free linear output head (gemma4_shrink narrower than the "
                             f"teacher), not {type(head).__name__}")
        return head

    def trainable_parameters(self) -> list[nn.Parameter]:
        if self.method == "ridge_head":
            return list(self.ridge_head().parameters())
        if self.method == "mezo" and self.zo_params == "norms_head":  # RMSNorm scales (incl. q / k norms) + the output head
            sel = [p for n, p in self.student.named_parameters() if p.requires_grad and ("norm" in n.lower() or n.startswith("head."))]
            if not sel:
                raise ValueError("zo_params norms_head: the student has no norm or head parameters")
            return sel
        return super().trainable_parameters()

    def training_step(self, batch: DistillBatch, batch_idx: int) -> torch.Tensor:
        if self.method == "mezo":
            return self._mezo_step(batch)
        if self.method == "ridge_head":
            return self._ridge_step(batch)
        return self._step(batch, "train")

    def _losses_no_grad(self, batch: DistillBatch, t_out: TeacherVisionOutput):
        s_out = self.student_outputs(batch)
        if s_out.image_token_lengths != t_out.image_token_lengths:
            raise RuntimeError(f"token-count mismatch student {s_out.image_token_lengths} vs teacher {t_out.image_token_lengths}")
        loss, logs = self.compute_losses(self.adapter(s_out), t_out)
        return loss.float(), logs, s_out

    def _mezo_step(self, batch: DistillBatch) -> torch.Tensor:
        """MeZO (Malladi et al. 2023): L(theta + eps z), L(theta - eps z) on one batch, the teacher once; step along z."""
        opt, sched, step = self.optimizers(), self.lr_schedulers(), self.global_step
        with torch.no_grad():
            t_out = self.teacher_outputs(batch)
            self.spsa.perturb(step, +1.0)
            lp, logs_p, s_out = self._losses_no_grad(batch, t_out)
            self.spsa.perturb(step, -2.0)
            lm, logs_m, _ = self._losses_no_grad(batch, t_out)
            self.spsa.perturb(step, +1.0)
            both = torch.stack([lp, lm])
            if self.trainer.world_size > 1:  # one estimate for every rank: the same direction, the mean loss difference
                both = self.all_gather(both).mean(0)
            g = (both[0] - both[1]) / (2.0 * self.spsa.eps)
            opt.zero_grad(set_to_none=True)
            self.spsa.set_grad(step, float(g))
            logs = {k: (logs_p[k].detach().float() + logs_m[k].detach().float()) / 2 for k in logs_p}
            logs.update(total=both.mean(), zo_projected_grad=g, fid_vis_cos=1.0 - self.cos_metric(s_out, t_out))
        opt.step()
        sched.step()
        self.log_losses(logs, "train", len(batch))
        return logs["total"]

    def _ridge_step(self, batch: DistillBatch) -> torch.Tensor:
        """Accumulate the head's least-squares statistics (even / odd steps apart); fit the head on the last step."""
        opt, step = self.optimizers(), self.global_step
        head, captured = self.ridge_head(), {}
        hook = head.register_forward_hook(lambda _m, inp, _o: captured.__setitem__("x", inp[0]))
        try:
            with torch.no_grad():
                t_out = self.teacher_outputs(batch)
                loss, logs, s_out = self._losses_no_grad(batch, t_out)
                y = self.teacher.embed_vision.embedding_pre_projection_norm(t_out.tokens.float())  # the LM's view of the target
                self.ridge_stats.add(captured["x"].reshape(-1, head.in_features), y.reshape(-1, head.out_features), part=step % 2)
                logs.update(total=loss.detach(), fid_vis_cos=1.0 - self.cos_metric(s_out, t_out))
        finally:
            hook.remove()
        # the last step of training: the step budget, or the data of the last epoch exhausted first (epochs drawn from the
        # mixture can be shorter than the first one, which Lightning's step estimate is based on)
        last = step + 1 >= int(self.trainer.estimated_stepping_batches) or (
            self.current_epoch == self.trainer.max_epochs - 1 and self.trainer.is_last_batch)
        if last and self.ridge_report is None:
            self._ridge_fit()
        opt.step()  # counts the step (no gradients: nothing changes)
        self.log_losses(logs, "train", len(batch))
        return logs["total"]

    @torch.no_grad()
    def _ridge_fit(self) -> None:
        from onboard_vlm.distill.zeroth_order import fit_ridge

        st = self.ridge_stats
        if self.trainer.world_size > 1:
            for t in (st.xx, st.xy, st.yy, st.n):
                t.copy_(self.trainer.strategy.reduce(t, reduce_op="sum"))
        head = self.ridge_head()
        wt, rep = fit_ridge(st, self.teacher.embed_vision.embedding_projection.weight, init_wt=head.weight.T, alphas=self.ridge_alphas)
        head.weight.copy_(wt.T.to(head.weight.dtype))
        rep["step"] = int(self.global_step)
        self.ridge_report = rep
        log.info("     ridge head fitted on %s tokens: alpha %g (CV LM-MSE %s), LM-MSE %.5f -> %.5f%s", f"{rep['tokens']:,}", rep["alpha"],
                 ", ".join(f"{a:g}: {v:.5f}" for a, v in zip(rep["alphas"], rep["cv_lm_mse"])), rep.get("init_lm_mse", float("nan")),
                 rep["fit_lm_mse"], " (WARNING: alpha at the edge of the grid)" if rep["alpha_at_grid_edge"] else "")

    def build_criterion(self) -> CompositeLoss:
        return CompositeLoss(self.cfg["criterion"])

    def setup(self, stage: str | None = None) -> None:
        """Load the teacher when training starts (skipped when every batch carries cached targets)."""
        if not self.uses_cache:
            _ = self.teacher
        else:
            log.info("     teacher targets come from the offline cache at %s; teacher weights not loaded", self.cfg["cache_root"])

    # -- forward pieces -------------------------------------------------------------------------
    def teacher_outputs(self, batch: DistillBatch) -> TeacherVisionOutput:
        if batch.cached_teacher is not None:
            return batch.cached_teacher
        return self.teacher.encode_vision(batch.teacher_inputs, sorted(self.layer_map.values()))

    def student_outputs(self, batch: DistillBatch) -> StudentVisionOutput:
        layers = sorted(self.layer_map)
        if getattr(self.student, "accepts_teacher_patches", False) and batch.teacher_inputs is not None:
            ti = batch.teacher_inputs  # Gemma-architecture students consume exactly the teacher's patch sequence
            return self.student(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids, return_layers=layers)
        return self.student(batch.student_images, batch.valid_token_mask, return_layers=layers)

    def compute_losses(self, s_proj: StudentVisionOutput, t_out: TeacherVisionOutput) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.criterion(s_proj, t_out)

    def _step(self, batch: DistillBatch, split: str, group: str | None = None) -> torch.Tensor:
        t_out = self.teacher_outputs(batch)
        s_out = self.student_outputs(batch)
        if s_out.image_token_lengths != t_out.image_token_lengths:
            raise RuntimeError(f"token-count mismatch student {s_out.image_token_lengths} vs teacher {t_out.image_token_lengths}")
        s_proj = self.adapter(s_out)
        loss, logs = self.compute_losses(s_proj, t_out)
        logs["total"] = loss.detach()
        if split == "train":
            with torch.no_grad():
                logs["fid_vis_cos"] = 1.0 - self.cos_metric(s_out, t_out)
        else:  # the same fidelity metrics in every task (onboard_vlm.distill.fidelity)
            logs.update(fidelity_metrics(s_out.tokens, t_out.tokens, t_out.image_token_lengths, self.lm_projector()))
        self.log_losses(logs, split, len(batch), group)
        return loss

    def lm_projector(self):
        """The checkpoint's frozen embed_vision (None when targets come from an offline cache)."""
        return None if self.uses_cache else self.teacher.project_to_lm

    def export(self, directory: str) -> None:
        """Inference export: student weights + config (the adapter is discarded)."""
        from onboard_vlm.students.io import save_student

        save_student(directory, self.student, self.cfg["student"])
        if self.ridge_report is not None:  # the closed-form fit behind this head
            import json
            import os

            with open(os.path.join(directory, "ridge_head.json"), "w") as f:
                json.dump(self.ridge_report, f, indent=1)
        log.info("     exported student (%s) to %s", describe_module(self.student), directory)

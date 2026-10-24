"""Exponential moving average of model weights (SegmentAnyTreeV2).

Place ``ModelEmaSwapIn`` before the evaluator hooks and ``ModelEmaSwapOut`` after them (before CheckpointSaver):
the evaluators then score the EMA weights, the trainer continues from the raw weights, and the EMA weights are
saved as model/model_ema_last.pth (and model_ema_best.pth when the evaluated metric improves).

hooks = [..., dict(type="ModelEmaSwapIn", decay=0.999, warmup_steps=200), dict(type="SemSegEvaluator"),
         dict(type="InsSegEvaluator"), dict(type="ModelEmaSwapOut"), dict(type="CheckpointSaver", save_freq=20), ...]
"""
import copy
import os

import torch

from pointcept.utils.comm import is_main_process

from .builder import HOOKS
from .default import HookBase


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


@HOOKS.register_module()
class ModelEmaSwapIn(HookBase):
    def __init__(self, decay=0.999, warmup_steps=0, every=1):
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.every = int(every)
        self.ema_state = None
        self.raw_state = None
        self.n_updates = 0

    def before_train(self):
        m = _unwrap(self.trainer.model)
        self.ema_state = {k: v.detach().clone().float() for k, v in m.state_dict().items()}
        # resume support: load EMA from the checkpoint directory if present
        path = os.path.join(self.trainer.cfg.save_path, "model", "model_ema_last.pth")
        if self.trainer.start_epoch > 0 and os.path.exists(path):
            ck = torch.load(path, map_location="cpu")
            self.ema_state = {k: v.float().to(next(iter(self.ema_state.values())).device) for k, v in ck["state_dict"].items()}
            self.n_updates = int(ck.get("n_updates", 0))
            self.trainer.logger.info(f"[EMA] resumed EMA weights from {path} (updates={self.n_updates})")
        self.trainer.ema_hook = self

    @torch.no_grad()
    def after_step(self):
        self.n_updates += 1
        if self.n_updates % self.every:
            return
        d = self.decay if self.n_updates > self.warmup_steps else min(self.decay, (1 + self.n_updates) / (10 + self.n_updates))
        for k, v in _unwrap(self.trainer.model).state_dict().items():
            e = self.ema_state[k]
            if v.dtype.is_floating_point:
                e.mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                e.copy_(v)

    @torch.no_grad()
    def after_epoch(self):
        if not self.trainer.cfg.evaluate or (self.trainer.epoch + 1) % self.trainer.cfg.eval_epoch:
            return
        m = _unwrap(self.trainer.model)
        self.raw_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.load_state_dict({k: v.to(self.raw_state[k].dtype) for k, v in self.ema_state.items()})
        self.trainer.logger.info(f"[EMA] evaluating EMA weights (decay {self.decay}, updates {self.n_updates})")


@HOOKS.register_module()
class ModelEmaSwapOut(HookBase):
    def __init__(self):
        self._best = -1.0

    @torch.no_grad()
    def after_epoch(self):
        hook = getattr(self.trainer, "ema_hook", None)
        if hook is None or hook.raw_state is None:
            return
        m = _unwrap(self.trainer.model)
        if is_main_process():
            model_dir = os.path.join(self.trainer.cfg.save_path, "model")
            os.makedirs(model_dir, exist_ok=True)
            ck = {"epoch": self.trainer.epoch + 1, "n_updates": hook.n_updates,
                  "state_dict": {k: v.cpu() for k, v in hook.ema_state.items()}}
            torch.save(ck, os.path.join(model_dir, "model_ema_last.pth.tmp"))
            os.replace(os.path.join(model_dir, "model_ema_last.pth.tmp"), os.path.join(model_dir, "model_ema_last.pth"))
            cur = self.trainer.comm_info.get("current_metric_value", None)
            if cur is not None and cur > self._best:
                self._best = cur
                torch.save(ck, os.path.join(model_dir, "model_ema_best.pth.tmp"))
                os.replace(os.path.join(model_dir, "model_ema_best.pth.tmp"), os.path.join(model_dir, "model_ema_best.pth"))
                self.trainer.logger.info(f"[EMA] new best EMA metric {cur:.4f}; saved model_ema_best.pth")
        m.load_state_dict(hook.raw_state)
        hook.raw_state = None

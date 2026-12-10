"""
Abstract base class + registry for training losses.

A *loss* supervises one capability of a method's :meth:`~core.base_method.BaseMethod.forward`
output against ground truth drawn from the sample. Losses are config-driven: the
training pipeline reads a **list** of ``{name, capability, weight, ...}`` entries,
builds each through this registry, and sums their scheduled weights.

Three consequences worth naming, because they are the reason for the indirection:
adding a supervision signal is a YAML edit; the data requirements of a run are
*computed* from its losses (``target_modalities``) rather than maintained by hand;
and an ablation over weights or schedules touches no source file.

Concrete losses register with ``@LOSSES.register("<loss>")``.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

from core.config_utils import getter
from core.registry import Registry

#: Single registry instance for all losses (name -> class).
LOSSES = Registry("loss")


class BaseLoss(ABC):
    """Base class for training losses."""

    #: Canonical registry name; set by ``@LOSSES.register(...)``.
    name: Optional[str] = None

    #: Which key of ``method.forward(sample)`` this loss scores. Subclasses set a
    #: default; a config entry may override it, so one loss can supervise
    #: different heads.
    capability: Optional[str] = None

    #: Dataset modalities the ground truth needs; unioned into what the training
    #: dataset loads.
    target_modalities: Tuple[str, ...] = ()

    #: Tuple losses score a *pair* of samples; the pipeline draws them from a pair
    #: dataset and calls ``loss(pred_a, pred_b, sample)``.
    pair_loss: bool = False

    #: Multiplier in the weighted sum (from config).
    weight: float = 1.0

    #: Epoch schedule: active on ``[start_epoch, end_epoch)``, ramping linearly
    #: from 0 to ``weight`` over the first ``warmup_epochs`` active epochs.
    #: Defaults keep every loss on for the whole run, so staged training is
    #: configuration rather than code.
    start_epoch: int = 0
    end_epoch: Optional[int] = None   # exclusive; None = never turns off
    warmup_epochs: int = 0

    def weight_at(self, epoch: int) -> float:
        """Scheduled weight at ``epoch``; 0.0 when the loss is inactive."""
        if epoch < self.start_epoch:
            return 0.0
        if self.end_epoch is not None and epoch >= self.end_epoch:
            return 0.0
        if self.warmup_epochs > 0:
            ramp = (epoch - self.start_epoch + 1) / float(self.warmup_epochs)
            if ramp < 1.0:
                return self.weight * max(0.0, ramp)
        return self.weight

    def configure(self, node: Any) -> None:
        """Hook for subclasses to read their own config keys (no-op by default)."""

    @classmethod
    def from_config(cls, node: Any = None, **common) -> "BaseLoss":
        """Build from one ``training.losses`` entry.

        The shared keys (capability / weight / schedule) are read here; anything
        loss-specific is deferred to :meth:`configure`.
        """
        get = getter(node)
        obj = cls()
        cap = get("capability", None)
        if cap is not None:
            obj.capability = str(cap)
        obj.weight = float(get("weight", cls.weight))
        obj.start_epoch = int(get("start_epoch", cls.start_epoch))
        end = get("end_epoch", cls.end_epoch)
        obj.end_epoch = None if end is None else int(end)
        obj.warmup_epochs = int(get("warmup_epochs", cls.warmup_epochs))
        obj.configure(node)
        return obj

    @abstractmethod
    def __call__(self, pred: Any, sample: Dict[str, Any]) -> Any:
        """Return the **unweighted** scalar loss (the pipeline applies the weight)."""
        raise NotImplementedError

"""
Abstract base class + registry for methods.

A *method* is anything that produces predictions: a pretrained model, a trainable
head, a classical algorithm, an external tool. It declares the tasks it can solve
and implements each of those tasks' **capability** — the typed interface the task
expects (see :mod:`methods.capabilities`).

The capability indirection is what makes the plugin design many-to-many: one
method can solve several tasks, one task can be solved by many methods, and
neither package imports the other (capabilities live with the methods, so
``methods`` never depends on ``tasks``).

Concrete methods register with ``@METHODS.register("<method>")``.
"""
from abc import ABC
from typing import Any, Dict, Optional, Tuple

from core.config_utils import section, strict_kwargs
from core.registry import Registry

#: Single registry instance for all methods (name -> class).
METHODS = Registry("method")


class BaseMethod(ABC):
    """Base class for methods.

    Subclasses additionally inherit the capability ABC of every task they support
    and list those task names in :attr:`supported_tasks`.
    """

    #: Canonical registry name; set by ``@METHODS.register(...)``.
    name: Optional[str] = None

    #: Tasks this method can solve (names from the TASKS registry).
    supported_tasks: Tuple[str, ...] = ()

    #: Dataset modalities this method consumes at inference time. Unioned into
    #: what the dataset loads when the method drives the loop (training).
    required_modalities: Tuple[str, ...] = ()

    def supports(self, task: str) -> bool:
        """True if this method can solve ``task``."""
        return task in self.supported_tasks

    # ── optional training hooks ──────────────────────────────────────────────
    # Implemented by trainable methods; the training pipeline degrades gracefully
    # when a method is inference-only.

    def trainable_parameters(self):
        """Parameters the optimiser should update (empty for frozen methods)."""
        return []

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Map a sample to ``{<capability>: prediction}`` for the losses to score.

        Keys are capability names so a loss can declare which output it supervises
        without knowing the method's internals.
        """
        raise NotImplementedError(f"{type(self).__name__} is not trainable")

    def state_dict(self) -> Dict[str, Any]:
        """Checkpointable state (weights, buffers). ``{}`` for stateless methods."""
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore :meth:`state_dict`."""

    def train(self, mode: bool = True) -> "BaseMethod":
        """Switch train/eval behaviour. No-op for methods without such a notion."""
        return self

    def eval(self) -> "BaseMethod":
        return self.train(False)

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def method_config(cls, cfg) -> Dict[str, Any]:
        """This method's own config block: ``methods.<name>`` as a dict."""
        return section(cfg, "methods", cls.name)

    @classmethod
    def from_config(cls, cfg, **common) -> "BaseMethod":
        """Build from ``methods.<name>``, rejecting keys the method does not declare.

        A typo in a hyper-parameter name is otherwise invisible: the run
        completes, the value stays at its default, and the resulting number looks
        like a modelling result rather than a configuration mistake.
        """
        return cls(**strict_kwargs(cls, cls.method_config(cfg), common,
                                   where=f"methods.{cls.name}"))

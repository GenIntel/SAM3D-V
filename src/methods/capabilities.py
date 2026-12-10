"""
Per-task method capabilities.

A *capability* is the typed interface a task expects from any method that solves
it: a small ABC declaring the prediction call and — this is the part that matters
— its **contract**: input frame, output frame, units, shape, and what ``None``
means.

The semantic contract is owned by the task; the interfaces live here so the
``methods`` package stays import-safe and free of any dependency on ``tasks``.

Two conventions worth keeping:

* ``None`` means "no prediction for this input", distinctly from a failure. Tasks
  count it and report coverage. A method that silently returns a plausible
  default instead is unfalsifiable.
* A capability may provide a **default implementation on top of a simpler
  primitive** ("implement dense features and inherit the standard matcher"). New
  methods then implement one small function and get the whole task, and every
  method that does so is compared under an identical downstream procedure.
"""

from abc import ABC, abstractmethod
from typing import Any


class ExampleCapability(ABC):
    """Capability for the ``example`` task: score one sample.

    Contract: return a finite float, or ``None`` when the sample carries nothing
    this method can score. Replace with your project's real capabilities — one
    per task, each documenting frames and units explicitly.
    """

    @abstractmethod
    def predict_example(self, sample: dict[str, Any]) -> float | None:
        raise NotImplementedError


class DerivedCapability(ABC):
    """Sketch of the primitive + default-implementation pattern.

    A method implements :meth:`predict_primitive`; the full prediction comes for
    free and is identical across every method that takes this route.
    """

    def predict_primitive(self, sample: dict[str, Any]) -> Any | None:
        """The small thing a method actually has to implement."""
        return None

    def predict_derived(self, sample: dict[str, Any]) -> Any | None:
        """The full prediction, built from the primitive by shared code."""
        primitive = self.predict_primitive(sample)
        if primitive is None:
            return None
        # from lib.<shared> import <shared_procedure>   # lazy: keeps imports light
        return primitive


class ObjectCapability(ABC):
    """Capability for reconstructing one object from one masked frame.

    Contract: the sample carries `rgb` and `mask` at the same resolution. The reconstruction comes
    back in the model's own object centric frame, never the dataset world frame, keyed by what the
    model produced: `rotation`, `translation`, `scale`, `mesh`, `gs`, `pointmap`. Returns None when
    the sample carries no image or no mask, since there is nothing to reconstruct.
    """

    @abstractmethod
    def predict_object(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError

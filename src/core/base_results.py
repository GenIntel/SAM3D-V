"""
Abstract base class + registry for results reporters.

A *reporter* turns a task's stored output records into figures and CSV tables. It
is registered under the **task name** it reports on, so reporting is
task-dependent but driven through one interface and one CLI command.

Reporting is deliberately a separate step from running: metrics are recomputed
from records, never from a live model. That is what makes cross-run comparison,
re-aggregation and paper-figure iteration cheap, and what lets a result be
re-plotted months after the checkpoint is gone.

Concrete reporters register with ``@RESULTS.register("<task>")``.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

from core.registry import Registry


def use_headless_backend() -> None:
    """Select a non-interactive matplotlib backend (reporters run on cluster nodes).

    Called at *reporting* time, not import time. Importing matplotlib here would
    put ~90 ms and a font-cache warning into every `import core` — including in
    DataLoader workers, which never plot anything. A reporter that draws calls
    this first; :meth:`BaseResults.report` does it for you.
    """
    try:
        import matplotlib
    except ImportError:  # pragma: no cover - plotting is an optional extra
        return
    if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
        matplotlib.use("Agg")

#: Single registry instance for all reporters (task name -> class).
RESULTS = Registry("results")


class BaseResults(ABC):
    """Base class for task results reporters."""

    #: Canonical registry name; set by ``@RESULTS.register(...)``. Equals the task name.
    name: Optional[str] = None

    #: Task whose records the reporter reads; its own name when None.
    records: Optional[str] = None

    @abstractmethod
    def load(self, paths: List[Path]) -> Any:
        """Parse the task's output record file(s) into a working structure."""
        raise NotImplementedError

    @abstractmethod
    def plot(self, data: Any, out_dir: Path, **opts) -> List[Path]:
        """Write figure(s); return the paths written (empty if none)."""
        raise NotImplementedError

    @abstractmethod
    def table(self, data: Any, out_dir: Path, **opts) -> List[Path]:
        """Write CSV table(s); return the paths written (empty if none)."""
        raise NotImplementedError

    def report(self, paths: List[Path], out_dir: Path, **opts) -> List[Path]:
        """Load once, then emit both figures and tables."""
        use_headless_backend()
        out_dir.mkdir(parents=True, exist_ok=True)
        data = self.load(paths)
        return [*self.plot(data, out_dir, **opts), *self.table(data, out_dir, **opts)]

    @classmethod
    def from_config(cls, cfg, **common) -> "BaseResults":
        return cls()

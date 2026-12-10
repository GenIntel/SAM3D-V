"""
Abstract base class + registry for tasks.

A *task* is an operation to be evaluated. It declares which modalities it needs
and which dataset shape to build, so the dataset loads exactly what the active
task requires — the wiring is derived from the declaration rather than configured
twice and left to drift.

A task **owns the semantics**: the coordinate frame, the units, the error metric,
what counts as a valid prediction. Several methods will implement it and none of
them can be the authority, so document the contract here and express it as a
capability ABC in :mod:`methods.capabilities`.

Concrete tasks register with ``@TASKS.register("<task>")`` and implement
:meth:`run`.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.config_utils import section
from core.errors import ConfigError, ContractError
from core.registry import Registry

#: Single registry instance for all tasks (name -> class).
TASKS = Registry("task")


class BaseTask(ABC):
    """Base class for tasks."""

    #: Canonical registry name; set by ``@TASKS.register(...)``.
    name: Optional[str] = None

    #: Modalities the task needs; forwarded to the dataset so it loads only these.
    required_modalities: Tuple[str, ...] = ()

    #: Which registered dataset **shape** to build ("sample", "pair", "sequence").
    #: A shape is abstract: which concrete dataset serves it is a property of how
    #: the dataset is *stored*, so the dataset config may remap it (see
    #: :meth:`resolve_dataset_kind`). A task never names a storage layout.
    dataset_kind: str = "sample"

    def resolve_dataset_kind(self, cfg) -> str:
        """Map this task's abstract shape to the concrete dataset for this dataset.

        ``dataset.kinds.<shape>: <registered name>`` lets a video dataset serve the
        ``sample`` shape from ``video_frame`` (frames stored inside sequence files)
        while a still dataset serves it from ``sample``. This is the one hook that
        makes every existing task run on video unchanged.
        """
        return section(cfg, "dataset", "kinds").get(self.dataset_kind, self.dataset_kind)

    def build_dataset(self, cfg, *, subset: Optional[str] = None,
                      methods: Sequence[Any] = (), **overrides):
        """Build this task's dataset, wiring in the modalities it must load.

        The union of the task's :attr:`required_modalities` and those of the
        methods being evaluated: a task states what its *metric* needs, a method
        what its *input* needs, and the dataset has to serve both. Resolve the
        methods before calling this, or a method's extra modality silently
        arrives as None.
        """
        from core.base_dataset import DATASETS

        modalities = list(self.required_modalities)
        for method in methods:
            for m in getattr(method, "required_modalities", ()):
                if m not in modalities:
                    modalities.append(m)
        return DATASETS.from_config(
            self.resolve_dataset_kind(cfg), cfg, subset=subset,
            modalities=modalities, **overrides)

    def write_record(self, cfg, payload: Dict[str, Any], *,
                     subset: Optional[str] = None, run_id: Optional[str] = None) -> Path:
        """Write one result record, with the config that produced it beside it.

        Records are **run-id'd, not overwritten**: a result whose exact
        configuration cannot be recovered is not reproducible, and a file that the
        next run replaces cannot be compared against. The resolved config is
        dumped next to it because ``--set`` overrides mean the file in version
        control is not what ran (§3.3).
        """
        import json
        import uuid
        from datetime import datetime, timezone

        # Timestamp for sortability + a short random tail: a bare
        # second-resolution stamp collides when two shards of an array job start
        # together, and a collision here silently overwrites a result.
        run_id = run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                            + "-" + uuid.uuid4().hex[:6])
        out_dir = self.output_dir(cfg)
        stem = f"{self.name}.{subset or 'all'}.{run_id}"

        payload = {"task": self.name, "subset": subset, "run_id": run_id,
                   "created": datetime.now(timezone.utc).isoformat(), **payload}
        record = out_dir / f"{stem}.json"
        with open(record, "w") as f:
            json.dump(payload, f, indent=2)

        try:
            from lib.config import ConfigLoader
            ConfigLoader.save(cfg, out_dir / f"{stem}.config.yaml")
        except Exception as exc:  # provenance must never lose you the result
            import warnings
            warnings.warn(f"could not save resolved config for {stem}: {exc}")
        return record

    def resolve_methods(self, cfg, default: Sequence[str] = ()) -> List[Any]:
        """Build the methods to evaluate, validating names and capabilities.

        Reads ``tasks.<task>.methods`` (where the CLI stashes ``-m``), falling
        back to ``default``. A method that does not declare support for this task
        fails **here**, at startup, rather than as an ``AttributeError`` mid-run.
        """
        from core.base_method import METHODS

        requested = section(cfg, "tasks", self.name).get("methods") or list(default)
        if not requested:
            return []
        unknown = [n for n in requested if n not in METHODS]
        if unknown:
            raise ConfigError(
                f"unknown method(s) {unknown} for task {self.name!r}. "
                f"Known: {METHODS.names()}")
        methods = [METHODS.from_config(n, cfg) for n in requested]
        unsupported = [m.name for m in methods if not m.supports(self.name)]
        if unsupported:
            raise ContractError(
                f"method(s) {unsupported} do not support task {self.name!r}")
        return methods

    def output_dir(self, cfg) -> Path:
        """Where this task writes its records: ``<root>/eval/<task>/``."""
        from core.layout import Layout

        d = Layout.from_config(cfg).eval_dir(self.name)
        d.mkdir(parents=True, exist_ok=True)
        return d

    @classmethod
    def from_config(cls, cfg, **common) -> "BaseTask":
        """Tasks are usually parameter-light and read ``cfg`` inside :meth:`run`.

        Override to pull values from ``tasks.<name>`` when a task needs them at
        construction time.
        """
        return cls()

    @abstractmethod
    def run(self, cfg, **kwargs) -> Any:
        """Evaluate the configured methods and write machine-readable records.

        Records — not printed tables — under :meth:`output_dir`, each carrying the
        config that produced it. Reporting is a separate step
        (:mod:`core.base_results`) so results can be re-aggregated and re-plotted
        months later without recomputation.
        """
        raise NotImplementedError

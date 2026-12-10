"""
Abstract base class + registry for datasets.

A dataset turns the on-disk layout into samples. It is handed a **modality list**
by the active task (or by the union of a training run's losses) and loads
**only** those — the single biggest performance lever in the design, since the
same class then serves a task needing ``[rgb]`` and one needing
``[rgb, mask, mesh, features]`` without either paying for the other.

Path resolution is uniform and lives in :class:`ModalityLoaderMixin`::

    metadata -> modalities.<modality>[.<variant>].rpath -> <root>/rpath -> loader

Variant selection reads a per-dataset choice (``mask_type: <variant>``) from the
config, so switching ground-truth masks for predicted ones is a config edit and
no code change anywhere.

Concrete datasets register with ``@DATASETS.register("<kind>")``. Two shapes
cover most needs: a *sample* dataset (one metadata file per item) and a *pair*
dataset (one relational record per item, modalities prefixed per endpoint).
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.config_utils import as_dict, build_kwargs
from core.layout import Layout
from core.modalities import MODALITIES
from core import meta as meta_io
from core.registry import Registry

try:  # torch is optional for the scaffold; datasets are Datasets when it is there
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover
    class _TorchDataset:  # type: ignore[no-redef]
        """Stand-in so the contracts import without torch installed."""

#: Single registry instance for all datasets (name -> class).
DATASETS = Registry("dataset")


class ModalityLoaderMixin:
    """Resolve + load modality payloads. Shared by every dataset shape.

    Sharing one implementation is the point: a sample dataset and a pair dataset
    must not be able to disagree about how a mask is decoded.
    """

    layout: Layout
    #: ``{<modality>: <variant>}`` — which production to read for each
    #: variant-keyed modality (from config: ``mask_type``, ``feature_type``, …).
    variant_of: Dict[str, str]
    #: Optional per-dataset loader overrides on top of ``MODALITIES``.
    loaders: Dict[str, Callable[[Path], Any]]

    def variant_for(self, modality: str) -> Optional[str]:
        if not MODALITIES.is_variant_keyed(modality):
            return None
        return self.variant_of.get(modality)

    def loader_for(self, modality: str) -> Optional[Callable[[Path], Any]]:
        return self.loaders.get(modality) or MODALITIES.loader_for(modality)

    def resolve(self, meta: Dict[str, Any], modality: str) -> Optional[Path]:
        """Absolute payload path for one modality of one sample, or None."""
        rel = meta_io.rpath(meta, modality, self.variant_for(modality))
        return None if rel is None else self.layout.resolve(rel)

    def load_modality(self, meta: Dict[str, Any], modality: str,
                      missing_ok: Optional[bool] = None) -> Any:
        """Load one modality of one sample.

        Returns None for an unproduced or missing modality under the ``ignore``
        missing-data policy; a dataset that silently substitutes zeros instead
        makes an incomplete preprocessing run look like a bad model.

        The payload is opened directly rather than probed with ``exists()`` first:
        on network storage that probe doubles the round-trips per sample, and the
        open would report the same absence anyway.
        """
        strict = (not missing_ok) if missing_ok is not None else (self.on_missing == "error")
        path = self.resolve(meta, modality)
        if path is None:
            return self._missing(modality, strict, "not produced")
        loader = self.loader_for(modality)
        if loader is None:
            from core.errors import ConfigError
            raise ConfigError(f"no loader declared for modality {modality!r}")
        try:
            return loader(path)
        except (FileNotFoundError, IsADirectoryError):
            return self._missing(modality, strict, f"recorded but absent at {path}")

    def _missing(self, modality: str, strict: bool, why: str) -> None:
        if strict:
            from core.errors import DataError
            raise DataError(f"modality {modality!r} unavailable for this sample: {why}")
        return None


class BaseDataset(ModalityLoaderMixin, _TorchDataset, ABC):
    """Abstract base for project datasets."""

    #: Canonical registry name; set by ``@DATASETS.register(...)``.
    name: Optional[str] = None

    def __init__(self, layout: Layout, subset: str, *,
                 modalities: Optional[List[str]] = None,
                 categories: Optional[List[str]] = None,
                 variant_of: Optional[Dict[str, str]] = None,
                 loaders: Optional[Dict[str, Callable[[Path], Any]]] = None,
                 transform: Optional[Callable] = None,
                 include_meta: bool = False, on_missing: str = "ignore", **_ignored):
        if on_missing not in ("ignore", "error"):
            from core.errors import ConfigError
            raise ConfigError(
                f"on_missing must be 'ignore' or 'error', got {on_missing!r}")
        #: What an unproduced or absent payload means. ``ignore`` yields None (the
        #: default: partial datasets are normal during preprocessing); ``error``
        #: raises, which is what you want once a dataset is meant to be complete —
        #: notably for the final evaluation run behind a published number.
        self.on_missing = on_missing
        self.layout = layout
        self.subset = subset
        self.modalities = list(modalities or [])
        self.categories = list(categories or [])
        self.variant_of = dict(variant_of or {})
        self.loaders = dict(loaders or {})
        #: Transforms live outside the dataset so the same data feeds evaluation,
        #: training and visualisation with different preprocessing.
        self.transform = transform
        #: When True each sample carries its raw metadata under ``sample["meta"]``
        #: (methods that need annotations, not just pixels).
        self.include_meta = include_meta

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]: ...

    @abstractmethod
    def get_categories(self) -> List[str]:
        """Categories actually present in this dataset instance."""

    @classmethod
    def from_config(cls, cfg, *, subset: Optional[str] = None,
                    modalities: Optional[List[str]] = None, **overrides) -> "BaseDataset":
        """Build from ``cfg.dataset``.

        ``subset`` / ``modalities`` normally come from the active task;
        ``overrides`` win over config values. Keys the constructor does not accept
        are dropped, so per-subclass extras and defaults are respected.
        """
        d = as_dict(getattr(cfg, "dataset", cfg))
        params = dict(d)
        params["layout"] = Layout.from_config(cfg)
        # `<modality>_type: <variant>` keys collapse into one variant mapping.
        params.setdefault("variant_of", {
            k[:-5]: v for k, v in d.items()
            if k.endswith("_type") and isinstance(v, str)
        })
        if subset is not None:
            params["subset"] = subset
        if modalities is not None:
            params["modalities"] = modalities
        return cls(**build_kwargs(cls, params, overrides))

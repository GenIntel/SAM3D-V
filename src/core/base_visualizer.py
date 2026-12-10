"""
Abstract base class + registry for modality visualizers.

A *visualizer* renders one modality of one sample as a **panel**, a
``lib.panel.Panel``: its drawing cut into a header and one band per row. The
visualise command resolves the requested modalities to visualizers, renders one
panel each, and composes them into one frame per sample, so
``--modalities rgb,mask,depth`` needs no dispatch code.

Per-sample state that several panels share (the decoded image, a loaded mesh, one
render) lives on :class:`VizContext` and is computed lazily and cached, so ``N``
panels never repeat the same expensive work ``N`` times.

Concrete visualizers register with ``@VISUALIZERS.register("<modality>")``.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from core.layout import Layout
from core.registry import Registry

#: Single registry instance for all visualizers (modality name -> class).
VISUALIZERS = Registry("visualizer")

#: Distinguishes "not computed yet" from a cached ``None`` (= nothing to show).
_UNSET = object()


@dataclass
class VizContext:
    """Per-sample state shared across the panels of one figure."""

    meta: Dict[str, Any]
    layout: Layout
    subset: str
    category: str
    sample_name: str

    #: ``{<modality>: <variant>}``, same convention as the dataset.
    variant_of: Dict[str, str] = field(default_factory=dict)
    device: str = "cpu"

    _cache: Dict[str, Any] = field(default_factory=dict, repr=False)

    def cached(self, key: str, produce: Callable[[], Any]) -> Any:
        """Memoise one shared artifact under ``key`` (``None`` is a valid result)."""
        value = self._cache.get(key, _UNSET)
        if value is _UNSET:
            value = produce()
            self._cache[key] = value
        return value

    def path(self, modality: str):
        """Absolute payload path for a modality of this sample, or None."""
        from core import meta as meta_io

        rel = meta_io.rpath(self.meta, modality, self.variant_of.get(modality))
        return None if rel is None else self.layout.resolve(rel)

    def rgb(self):
        """The reference image as ``HxWx3`` uint8 RGB (cached); None if absent."""
        def _load():
            p = self.path("rgb")
            if p is None or not p.exists():
                return None
            import cv2

            img = cv2.imread(str(p))
            return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return self.cached("rgb", _load)

    def image_size(self) -> Optional[Tuple[int, int]]:
        """Target ``(H, W)``: the reference image size, else the annotated size."""
        rgb = self.rgb()
        if rgb is not None:
            return rgb.shape[0], rgb.shape[1]
        size = self.meta.get("size")
        if size and len(size) >= 2:
            return int(round(float(size[0]))), int(round(float(size[1])))
        return None


class BaseVisualizer(ABC):
    """Base class for modality visualizers."""

    #: Canonical registry name; set by ``@VISUALIZERS.register(...)``. Usually the
    #: modality name, but a modality may have several views (e.g. raw + overlay).
    name: Optional[str] = None

    #: Modalities this panel reads; the visualise command checks availability
    #: before rendering so a missing modality is reported, not crashed on.
    required_modalities: Tuple[str, ...] = ()

    @abstractmethod
    def panel(self, ctx: VizContext) -> Any:
        """Render one ``lib.panel.Panel``, or None when nothing to show."""
        raise NotImplementedError

    @classmethod
    def from_config(cls, cfg, **common) -> "BaseVisualizer":
        return cls()

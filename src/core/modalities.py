"""
The modality declaration — one place, consulted everywhere.

A **modality** is one kind of per-sample payload with a uniform on-disk
representation and a single loader. Two properties must be declared exactly once:

* ``variant_keyed`` — whether the metadata record nests productions under a
  variant key (``modalities.<m>.<variant>.rpath``) or is flat
  (``modalities.<m>.rpath``);
* ``loader`` — how the payload file becomes an in-memory object.

Declaring these centrally is not a stylistic choice. The reference project this
template was extracted from spells the variant-keyed set out three times, in two
different places, with two different memberships — and the resulting silent
mismatch is the kind of bug that looks like data corruption.

Register a project's modalities at import time::

    from core.modalities import MODALITIES, ModalitySpec
    from lib import loaders

    MODALITIES.add(ModalitySpec("rgb",  loader=loaders.load_image, default_ext=".jpg"))
    MODALITIES.add(ModalitySpec("mask", loader=loaders.load_mask, default_ext=".png",
                                variant_keyed=True))
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.errors import RegistryError


#: The two entities a payload can belong to. A *frame* modality has one payload
#: per image; a *sequence* modality has one per video / multi-view capture (a
#: point cloud, a camera trajectory, a clip caption). Which one a modality is, is
#: a property of the modality — so it is declared here, never guessed at read time.
LEVEL_FRAME = "frame"
LEVEL_SEQUENCE = "sequence"
LEVELS = (LEVEL_FRAME, LEVEL_SEQUENCE)


@dataclass(frozen=True)
class ModalitySpec:
    """Declaration of one modality."""

    name: str

    #: Nested ``{<variant>: {rpath, processed, ...}}`` records instead of a flat one.
    #: Use this whenever you expect to compare productions (GT vs. predicted,
    #: model A vs. model B). Migrating flat -> variant-keyed later is painful.
    variant_keyed: bool = False

    #: ``"frame"`` (one payload per image) or ``"sequence"`` (one per video).
    level: str = LEVEL_FRAME

    #: ``(abs_path) -> object``. ``None`` means "path only" (e.g. meshes handed to
    #: an external renderer).
    loader: Optional[Callable[[Path], Any]] = None

    #: Extension used when a preprocessor asks the layout for an output path.
    default_ext: str = ""

    #: Modalities that must exist before this one can be produced (the stage DAG).
    requires: tuple = ()

    description: str = ""


class ModalityRegistry:
    """Name -> :class:`ModalitySpec`. Instance-valued, unlike :class:`Registry`."""

    def __init__(self) -> None:
        self._specs: Dict[str, ModalitySpec] = {}

    def add(self, spec: ModalitySpec, *, replace: bool = False) -> ModalitySpec:
        if spec.name in self._specs and not replace and self._specs[spec.name] != spec:
            raise RegistryError(f"modality {spec.name!r} already declared")
        if spec.level not in LEVELS:
            raise RegistryError(
                f"modality {spec.name!r}: level must be one of {LEVELS}, got {spec.level!r}")
        self._specs[spec.name] = spec
        return spec

    def declare(self, name: str, **kwargs) -> ModalitySpec:
        """Convenience: build and add a spec in one call."""
        return self.add(ModalitySpec(name=name, **kwargs))

    def get(self, name: str) -> ModalitySpec:
        try:
            return self._specs[name]
        except KeyError:
            raise RegistryError(
                f"unknown modality {name!r}. Declared: {', '.join(self.names()) or '<none>'}"
            )

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def names(self) -> List[str]:
        return sorted(self._specs)

    def list(self) -> Dict[str, ModalitySpec]:
        return dict(self._specs)

    # ── the questions the rest of the framework asks ─────────────────────────

    def is_variant_keyed(self, name: str) -> bool:
        spec = self._specs.get(name)
        return bool(spec and spec.variant_keyed)

    def variant_keyed_names(self) -> List[str]:
        return sorted(n for n, s in self._specs.items() if s.variant_keyed)

    def loader_for(self, name: str) -> Optional[Callable[[Path], Any]]:
        spec = self._specs.get(name)
        return spec.loader if spec else None

    def ext_for(self, name: str) -> str:
        spec = self._specs.get(name)
        return spec.default_ext if spec else ""

    def requires(self, name: str) -> tuple:
        spec = self._specs.get(name)
        return spec.requires if spec else ()

    def level_of(self, name: str) -> str:
        """``"frame"`` or ``"sequence"``; frame for anything undeclared."""
        spec = self._specs.get(name)
        return spec.level if spec else LEVEL_FRAME

    def by_level(self, level: str, names: Optional[List[str]] = None) -> List[str]:
        """Split a modality list by level — how a sequence dataset knows which of
        the requested modalities to read once per sequence and which per frame."""
        pool = names if names is not None else self.names()
        return [n for n in pool if self.level_of(n) == level]

    def resolution_order(self, names: List[str]) -> List[str]:
        """Order ``names`` so every dependency comes before its dependents.

        A **permutation** of ``names``, never a superset: ``resolution_order(["mask"])``
        is ``["mask"]``, not ``["rgb", "mask"]``. Running one stage must not drag
        its prerequisites into the run — patching a single modality is the most
        common invocation, and re-running everything upstream of it is both
        expensive and surprising. Whether the prerequisites already exist on disk
        is checked per sample by the stage itself
        (:meth:`core.base_preprocessor.BasePreprocessor.missing_prerequisites`).
        """
        requested = list(dict.fromkeys(names))
        wanted = set(requested)
        ordered: List[str] = []
        seen = set()

        def visit(n: str, stack: tuple = ()):
            if n in seen:
                return
            if n in stack:
                raise RegistryError(f"cyclic modality dependency: {' -> '.join(stack + (n,))}")
            for dep in self.requires(n):
                if dep in wanted:          # order against co-requested stages only
                    visit(dep, stack + (n,))
            seen.add(n)
            ordered.append(n)

        for n in requested:
            visit(n)
        return ordered


#: The single process-wide modality declaration.
MODALITIES = ModalityRegistry()

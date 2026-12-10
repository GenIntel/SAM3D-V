"""
On-disk layout of a dataset root.

Every path convention of the data axis lives here and nowhere else, so a project
that wants a different tree overrides one dataclass instead of editing string
literals scattered across preprocessors, datasets and visualizers.

The default layout::

    <root>/
    ├── meta/
    │   ├── frames/<subset>/<category>/<name>.yaml             source of truth (stills)
    │   ├── frames_processed/<subset>/<category>/<name>.yaml    + modality records
    │   ├── sequences/<subset>/<category>/<sequence>.yaml       source of truth (video)
    │   ├── sequences_processed/<subset>/<category>/<sequence>.yaml
    │   └── index/<tree>.<subset>.msgpack                       derived cache
    ├── pairs/<subset>/<category>.yaml                          relational annotations
    ├── <modality>/<subset>/[<variant>/]<category>/<name>.<ext>              frame payload
    ├── <modality>/<subset>/[<variant>/]<category>/<sequence>/<name>.<ext>   frame-in-video
    ├── <modality>/<subset>/[<variant>/]<category>/<sequence>.<ext>          sequence payload
    └── eval/<task>/                                            task outputs + reports

Three invariants the rest of the framework relies on:

* payload trees **mirror** the meta tree (same ``<subset>/<category>/…`` suffix),
  which is what makes modalities joinable without a database;
* paths stored inside metadata are **relative to root**, which is what makes a
  dataset relocatable between a laptop and a cluster mount;
* a sequence adds exactly one directory level to a frame payload path, and its
  own payloads sit where a frame of the same name would — so the video layout is
  the still layout with one optional component, not a second scheme.
"""
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Union

from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE


@dataclass(frozen=True)
class Layout:
    """Resolves every path of one dataset root. Immutable; use :meth:`with_`."""

    root: Path

    # Directory names — override per project, not per call site.
    meta_dirname: str = "meta"
    frames_dirname: str = "frames"
    processed_frames_dirname: str = "frames_processed"
    sequences_dirname: str = "sequences"
    processed_sequences_dirname: str = "sequences_processed"
    index_dirname: str = "index"
    pairs_dirname: str = "pairs"
    eval_dirname: str = "eval"
    taxonomy_dirname: str = "taxonomy"

    meta_suffix: str = ".yaml"
    index_suffix: str = ".msgpack"

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))

    def with_(self, **changes) -> "Layout":
        """Return a copy with some fields replaced."""
        return replace(self, **changes)

    # ── metadata ─────────────────────────────────────────────────────────────
    #
    # The frame tree and the sequence tree are peers, parameterised by `level`
    # rather than forked into two classes: everything below is one code path.

    @property
    def meta_root(self) -> Path:
        return self.root / self.meta_dirname

    def tree_name(self, level: str = LEVEL_FRAME, processed: bool = False) -> str:
        """Directory name of the metadata tree for ``level``."""
        if level == LEVEL_SEQUENCE:
            return self.processed_sequences_dirname if processed else self.sequences_dirname
        return self.processed_frames_dirname if processed else self.frames_dirname

    def meta_tree(self, level: str = LEVEL_FRAME, processed: bool = False) -> Path:
        return self.meta_root / self.tree_name(level, processed)

    def meta_subset_dir(self, subset: str, level: str = LEVEL_FRAME,
                        processed: bool = False) -> Path:
        return self.meta_tree(level, processed) / subset

    def meta_category_dir(self, subset: str, category: str, level: str = LEVEL_FRAME,
                          processed: bool = False) -> Path:
        return self.meta_subset_dir(subset, level, processed) / category

    def meta_path(self, subset: str, category: str, name: str,
                  level: str = LEVEL_FRAME, processed: bool = False) -> Path:
        return (self.meta_category_dir(subset, category, level, processed)
                / f"{name}{self.meta_suffix}")

    # Frame-level aliases (the common case reads better without `level=`).
    def frames_root(self, processed: bool = False) -> Path:
        return self.meta_tree(LEVEL_FRAME, processed)

    def frames_dir(self, subset: str, processed: bool = False) -> Path:
        return self.meta_subset_dir(subset, LEVEL_FRAME, processed)

    def category_dir(self, subset: str, category: str, processed: bool = False) -> Path:
        return self.meta_category_dir(subset, category, LEVEL_FRAME, processed)

    def meta_file(self, subset: str, category: str, name: str,
                  processed: bool = False) -> Path:
        return self.meta_path(subset, category, name, LEVEL_FRAME, processed)

    # Sequence-level aliases.
    def sequences_root(self, processed: bool = False) -> Path:
        return self.meta_tree(LEVEL_SEQUENCE, processed)

    def sequences_dir(self, subset: str, processed: bool = False) -> Path:
        return self.meta_subset_dir(subset, LEVEL_SEQUENCE, processed)

    def sequence_meta_file(self, subset: str, category: str, sequence: str,
                           processed: bool = False) -> Path:
        return self.meta_path(subset, category, sequence, LEVEL_SEQUENCE, processed)

    # ── payloads ─────────────────────────────────────────────────────────────

    def payload_rpath(self, modality: str, subset: str, category: str, name: str,
                      ext: str, variant: Optional[str] = None,
                      sequence: Optional[str] = None) -> Path:
        """Root-**relative** payload path — the value stored as ``rpath``.

        ``<modality>/<subset>/[<variant>/]<category>/[<sequence>/]<name><ext>``

        One function covers all three cases, which is why video does not need a
        parallel path scheme:

        * a still frame     — ``sequence=None``
        * a frame of a video — ``sequence="<sequence>"``, ``name="<frame>"``
        * a whole sequence  — ``sequence=None``, ``name="<sequence>"``
        """
        ext = ext if ext.startswith(".") or not ext else "." + ext
        parts = [modality, subset]
        if variant:
            parts.append(variant)
        parts.append(category)
        if sequence:
            parts.append(sequence)
        parts.append(f"{name}{ext}")
        return Path(*parts)

    def payload_path(self, *args, **kwargs) -> Path:
        """Absolute payload path (see :meth:`payload_rpath` for the signature)."""
        return self.root / self.payload_rpath(*args, **kwargs)

    def resolve(self, rpath: Union[str, Path]) -> Path:
        """Absolute path for an ``rpath`` read out of a metadata record."""
        return self.root / Path(rpath)

    def modality_root(self, modality: str, subset: Optional[str] = None,
                      variant: Optional[str] = None) -> Path:
        p = self.root / modality
        if subset:
            p = p / subset
        if variant:
            p = p / variant
        return p

    def taxonomy_dir(self, modality: str) -> Path:
        """Per-dataset label space for a modality with discrete ids.

        Label spaces are dataset-scoped on purpose: two datasets may both have a
        ``person`` category with entirely different part ids.
        """
        return self.root / modality / self.taxonomy_dirname

    # ── derived / output ─────────────────────────────────────────────────────

    def index_file(self, subset: str, level: str = LEVEL_FRAME,
                   processed: bool = False) -> Path:
        tree = self.tree_name(level, processed)
        return self.meta_root / self.index_dirname / f"{tree}.{subset}{self.index_suffix}"

    def pairs_dir(self, subset: str) -> Path:
        return self.root / self.pairs_dirname / subset

    def pairs_file(self, subset: str, category: str) -> Path:
        return self.pairs_dir(subset) / f"{category}{self.meta_suffix}"

    def pairs_index_file(self, subset: str) -> Path:
        return self.pairs_dir(subset) / f"_index{self.index_suffix}"

    def eval_dir(self, task: str) -> Path:
        return self.root / self.eval_dirname / task

    # ── discovery ────────────────────────────────────────────────────────────

    def categories(self, subset: str, *, processed: bool = False,
                   level: str = LEVEL_FRAME) -> List[str]:
        """Category names present on disk for ``subset`` (sorted, may be empty)."""
        d = self.meta_subset_dir(subset, level, processed)
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir())

    def subsets(self, *, processed: bool = False, level: str = LEVEL_FRAME) -> List[str]:
        """Subset names present on disk (sorted, may be empty)."""
        d = self.meta_tree(level, processed)
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir())

    def sequences(self, subset: str, category: str, *,
                  processed: bool = False) -> List[str]:
        """Sequence ids present on disk for one category (sorted, may be empty)."""
        d = self.meta_category_dir(subset, category, LEVEL_SEQUENCE, processed)
        if not d.is_dir():
            return []
        return sorted(p.stem for p in d.glob(f"*{self.meta_suffix}"))

    def has_level(self, level: str, processed: Optional[bool] = None) -> bool:
        """True if this root carries a metadata tree at ``level``.

        How a dataset config-free caller (a smoke test, a `doctor` command) tells
        a video dataset from a still one without being told.
        """
        states = (True, False) if processed is None else (processed,)
        return any(self.meta_tree(level, p).is_dir() for p in states)

    @classmethod
    def from_config(cls, cfg) -> "Layout":
        """Build from ``cfg.dataset`` (``root_dir`` plus any ``layout.*`` keys)."""
        from core.config_utils import as_dict

        d = as_dict(getattr(cfg, "dataset", cfg))
        root = d.get("root_dir") or d.get("root")
        if not root:
            from core.errors import ConfigError
            raise ConfigError("dataset config has no 'root_dir'")
        fields = {f for f in cls.__dataclass_fields__ if f != "root"}
        overrides = {k: v for k, v in as_dict(d.get("layout", {})).items() if k in fields}
        return cls(root=Path(root), **overrides)

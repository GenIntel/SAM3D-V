"""
Enumerating metadata units across the bootstrap and processed trees.

**This is the one place that decides which metadata files exist.** Datasets,
preprocessors and the frame resolver all call it, so they cannot disagree about
what the dataset contains.

The rule it implements, and the reason it exists:

    Union the unit names from BOTH trees, then prefer the processed file
    **per unit** — never per category directory.

Preferring per *directory* is the intuitive shortcut and it silently loses data.
A dataset is normally in a partially-processed state: `frames_processed/<cat>/`
exists as soon as the *first* sample of that category is promoted, and a
directory-level preference then hides every sample still sitting in
`frames/<cat>/`. The symptom is a dataset that quietly shrinks to the handful of
samples processed so far — no error, no warning, and a preprocessing run that
"finishes" having skipped almost everything.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from core.layout import Layout
from core.modalities import LEVEL_FRAME


@dataclass(frozen=True)
class UnitRef:
    """One metadata file: where it is, and what it identifies."""

    path: Path        #: the file to read (processed when present, else bootstrap)
    category: str
    name: str         #: sample name, or sequence id at sequence level
    processed: bool   #: True when `path` is in the processed tree


def unit_path(layout: Layout, subset: str, category: str, name: str,
              level: str = LEVEL_FRAME) -> Optional[Path]:
    """The metadata file for one unit — processed if it exists, else bootstrap.

    Returns None when neither tree has it.
    """
    processed = layout.meta_path(subset, category, name, level, processed=True)
    if processed.exists():
        return processed
    base = layout.meta_path(subset, category, name, level, processed=False)
    return base if base.exists() else None


def categories(layout: Layout, subset: str, level: str = LEVEL_FRAME) -> List[str]:
    """Categories present in either tree."""
    return sorted(set(layout.categories(subset, processed=True, level=level))
                  | set(layout.categories(subset, processed=False, level=level)))


def unit_names(layout: Layout, subset: str, category: str,
               level: str = LEVEL_FRAME) -> List[str]:
    """Unit names present in either tree, for one category."""
    names = set()
    for processed in (True, False):
        d = layout.meta_category_dir(subset, category, level, processed)
        if d.is_dir():
            names |= {p.stem for p in d.glob(f"*{layout.meta_suffix}")}
    return sorted(names)


def enumerate_units(layout: Layout, subset: str, level: str = LEVEL_FRAME,
                    categories_filter: Optional[List[str]] = None,
                    max_per_category: int = 0) -> List[UnitRef]:
    """Every metadata unit of ``subset``, merged across both trees.

    ``max_per_category`` is applied **after** merging, so a cap never depends on
    how far preprocessing happens to have got.
    """
    cats = list(categories_filter) if categories_filter else categories(layout, subset, level)
    refs: List[UnitRef] = []
    for category in cats:
        names = unit_names(layout, subset, category, level)
        if max_per_category > 0:
            names = names[:max_per_category]
        for name in names:
            path = unit_path(layout, subset, category, name, level)
            if path is None:  # raced with a delete; skip rather than fail the run
                continue
            refs.append(UnitRef(path=path, category=category, name=name,
                                processed=layout.meta_tree(level, True) in path.parents))
    return refs


def progress(layout: Layout, subset: str,
             level: str = LEVEL_FRAME) -> Dict[str, Dict[str, int]]:
    """``{category: {"total": n, "processed": k}}`` — how far preprocessing got.

    Cheap (a directory listing per category) and the honest answer to "is this
    dataset ready", which a length alone cannot give once partial states exist.
    """
    out: Dict[str, Dict[str, int]] = {}
    for category in categories(layout, subset, level):
        refs = enumerate_units(layout, subset, level, [category])
        out[category] = {"total": len(refs),
                         "processed": sum(r.processed for r in refs)}
    return out

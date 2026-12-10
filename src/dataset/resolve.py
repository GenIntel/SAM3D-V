"""
Locating one frame's metadata, wherever it is stored.

A frame lives in one of two places: its own file under ``meta/frames/``, or an
entry in the ``frames:`` list of a file under ``meta/sequences/``. Callers that
address a frame by ``(category, name[, sequence])`` — the pair dataset, the video
frame dataset, a task reading a record — must not each grow their own version of
this lookup, so it lives here once.

The returned object is a **modality-carrying dict** in both cases, which is why
every accessor in :mod:`core.meta` then works on it unchanged.
"""

from typing import Any

from core import meta as meta_io
from core.layout import Layout
from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE


class MetaStore:
    """Caching reader for both metadata trees of one dataset root."""

    def __init__(self, layout: Layout, subset: str, enable_cache: bool = True):
        self.layout = layout
        self.subset = subset
        self.enable_cache = enable_cache
        self._cache: dict[str, dict[str, Any]] = {}

    # ── files ────────────────────────────────────────────────────────────────

    def _read(self, category: str, name: str, level: str) -> dict[str, Any]:
        """Read one unit through the shared per-unit tree preference."""
        from core.enumeration import unit_path

        key = f"{level}:{category}/{name}"
        if self.enable_cache and key in self._cache:
            return self._cache[key]
        path = unit_path(self.layout, self.subset, category, name, level)
        data = meta_io.load_meta(path) if path is not None else {}
        if self.enable_cache:
            self._cache[key] = data
        return data

    def frame_file(self, category: str, name: str) -> dict[str, Any]:
        """A standalone frame metadata file (still-image datasets)."""
        return self._read(category, name, LEVEL_FRAME)

    def sequence_file(self, category: str, sequence: str) -> dict[str, Any]:
        """A whole sequence metadata file (video datasets)."""
        return self._read(category, sequence, LEVEL_SEQUENCE)

    # ── frames ───────────────────────────────────────────────────────────────

    def frame(self, category: str, name: str, sequence: str | None = None) -> dict[str, Any]:
        """The modality-carrying dict for one frame.

        With ``sequence``, the frame is looked up **by name** inside that
        sequence's file; without it, the standalone frame file is read. Name — not
        list position — is the cross-file address: dropping a bad frame from a
        sequence must not silently renumber every reference to it.
        """
        if sequence is None:
            return self.frame_file(category, name)
        found = meta_io.find_frame(self.sequence_file(category, sequence), name)
        if found is None:
            from core.errors import DataError

            raise DataError(f"frame {name!r} not in sequence {category}/{sequence} ({self.subset})")
        return found[1]

    def sequence_and_frame(self, category: str, sequence: str, name: str) -> tuple:
        """``(sequence_meta, frame_entry)`` — for readers that need both levels
        (a frame payload plus the sequence's cameras or point cloud)."""
        seq = self.sequence_file(category, sequence)
        found = meta_io.find_frame(seq, name)
        if found is None:
            from core.errors import DataError

            raise DataError(f"frame {name!r} not in sequence {category}/{sequence} ({self.subset})")
        return seq, found[1]

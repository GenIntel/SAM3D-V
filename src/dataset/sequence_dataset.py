"""
The sequence dataset: one item per video (or per clip window).

Yields sequence-level modalities once and frame-level modalities as an ordered
list over the clip — the split comes from the modality declaration
(``level="sequence"``), not from a per-dataset list, so a task asking for
``["rgb", "point_cloud"]`` gets each at its natural granularity without saying so.

Temporal sampling is configuration: ``clip_length`` / ``clip_stride`` /
``frame_sampling`` turn one sequence into one item (whole video), a sliding
window of items, or a fixed-size random or uniform subsample. Sampling belongs
here rather than in a task because it changes what an *item* is, and tasks are
written against items.
"""

import random
from typing import Any

from core import meta as meta_io
from core.base_dataset import DATASETS, BaseDataset
from core.errors import ConfigError
from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE, MODALITIES
from dataset.resolve import MetaStore

#: How a clip's frames are drawn from a sequence.
SAMPLINGS = ("all", "window", "uniform", "random")


@DATASETS.register("sequence", "video")
class SequenceDataset(BaseDataset):
    """Serve whole sequences, or fixed-length clips cut from them."""

    def __init__(
        self,
        *args,
        clip_length: int = 0,
        clip_stride: int = 1,
        frame_sampling: str = "all",
        max_sequences: int = 0,
        max_frames_per_sequence: int = 0,
        seed: int = 0,
        enable_cache: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if frame_sampling not in SAMPLINGS:
            raise ConfigError(f"frame_sampling must be one of {SAMPLINGS}, got {frame_sampling!r}")
        self.clip_length = clip_length
        self.clip_stride = max(1, clip_stride)
        self.frame_sampling = frame_sampling
        self.max_sequences = max_sequences
        self.max_frames_per_sequence = max_frames_per_sequence
        self.seed = seed
        self.enable_cache = enable_cache
        self._epoch = 0
        self.store = MetaStore(self.layout, self.subset, enable_cache)

        # Split the requested modalities by declared level, once.
        self.sequence_modalities = MODALITIES.by_level(LEVEL_SEQUENCE, self.modalities)
        self.frame_modalities = MODALITIES.by_level(LEVEL_FRAME, self.modalities)

        self._items = self._build_index()

    # ── index ────────────────────────────────────────────────────────────────

    def _build_index(self) -> list[tuple[str, str, tuple[int, ...]]]:
        """``[(category, sequence, frame_indices), ...]`` — one entry per item."""
        from core.enumeration import enumerate_units
        from core.errors import DataError

        refs = enumerate_units(self.layout, self.subset, LEVEL_SEQUENCE, self.categories or None)
        if not refs:
            raise DataError(f"no sequences for subset {self.subset!r} under {self.layout.root}")

        rng = random.Random(self.seed + self._epoch)
        items: list[tuple[str, str, tuple[int, ...]]] = []
        n_seq = 0
        for ref in refs:
            if self.max_sequences and n_seq >= self.max_sequences:
                break
            total = meta_io.n_frames(self.store.sequence_file(ref.category, ref.name))
            if total == 0:
                continue
            n_seq += 1
            for clip in self._clips(total, rng):
                items.append((ref.category, ref.name, clip))
        return items

    def set_epoch(self, epoch: int) -> None:
        """Re-draw randomly-sampled clips for a new epoch.

        Clip membership is fixed at construction so that ``__len__`` is stable and
        workers agree on it. That makes ``frame_sampling: random`` degenerate
        without this hook: every epoch would train on the *same* random frames,
        which is not sampling, it is an unlucky fixed subset. Call this from the
        training loop; ``seed + epoch`` keeps runs reproducible.
        """
        if epoch == self._epoch:
            return
        self._epoch = epoch
        if self.frame_sampling == "random":
            self._items = self._build_index()

    def _clips(self, total: int, rng: random.Random) -> list[tuple[int, ...]]:
        """Frame index tuples for one sequence of ``total`` frames."""
        cap = self.max_frames_per_sequence or total
        length = self.clip_length or min(total, cap)

        if self.frame_sampling == "all" and not self.clip_length:
            return [tuple(range(min(total, cap)))]
        if self.frame_sampling in ("all", "window"):
            # Sliding window: one item per start position, dropping a short tail.
            starts = range(0, max(1, total - length + 1), self.clip_stride)
            return [tuple(range(s, s + length)) for s in starts if s + length <= total]
        if self.frame_sampling == "uniform":
            if length >= total:
                return [tuple(range(total))]
            step = (total - 1) / float(length - 1) if length > 1 else 0
            return [tuple(sorted({int(round(i * step)) for i in range(length)}))]
        # random: one clip per sequence, deterministic under `seed`
        length = min(length, total)
        return [tuple(sorted(rng.sample(range(total), length)))]

    # ── protocol ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        category, sequence, frame_idx = self._items[idx]
        seq_meta = self.store.sequence_file(category, sequence)
        entries = [meta_io.frame_entry(seq_meta, i) for i in frame_idx]

        sample: dict[str, Any] = {
            "category": category,
            "sequence": sequence,
            "subset": self.subset,
            "index": idx,
            "frame_indices": list(frame_idx),
            "frame_names": [e.get("name") for e in entries],
        }
        for modality in self.sequence_modalities:
            sample[modality] = self.load_modality(seq_meta, modality)
        for modality in self.frame_modalities:
            # Frame modalities arrive as a list in clip order; a `None` marks one
            # unproduced frame rather than invalidating the whole clip.
            sample[modality] = [self.load_modality(e, modality) for e in entries]
        if self.include_meta:
            sample["meta"] = seq_meta
            sample["frame_meta"] = entries
        return self.transform(sample) if self.transform else sample

    def get_categories(self) -> list[str]:
        return sorted({c for c, _, _ in self._items})

    def get_sequences(self, category: str | None = None) -> list[str]:
        return sorted({s for c, s, _ in self._items if category in (None, c)})

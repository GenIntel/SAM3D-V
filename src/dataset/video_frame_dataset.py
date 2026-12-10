"""
Video frames served as flat single samples.

Flattens a sequence dataset to one item per frame, in the sample shape a task already consumes.
Every sample carries its category, sequence and frame name, the frame level modalities, and the
sequence level ones attached to each frame of their sequence.

The dataset config picks this adapter and which frames it serves:

    dataset:
      kinds:
        sample: video_frame
      frame_stride: 1 # every nth frame
      process_sequence: true # false serves only the frames named below
      frames: []
"""

from typing import Any

from core import meta as meta_io
from core.base_dataset import DATASETS, BaseDataset
from core.errors import ConfigError
from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE, MODALITIES
from dataset.resolve import MetaStore


# sequence names, from a flat list or from the per category mapping the config holds
def _names(sequences):
    if not sequences:
        return set()
    if isinstance(sequences, dict):
        return {str(n) for names in sequences.values() for n in names}
    return {str(n) for n in sequences}


@DATASETS.register("video_frame", "sequence_frames")
class VideoFrameDataset(BaseDataset):
    """Serve every frame of every sequence as an independent sample."""

    def __init__(
        self,
        *args,
        max_samples: int = 0,
        max_frames_per_sequence: int = 0,
        max_sequences: int = 0,
        sequences: tuple = (),
        frame_stride: int = 1,
        process_sequence: bool = True,
        frames: tuple = (),
        enable_cache: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.max_samples = max_samples
        self.max_frames_per_sequence = max_frames_per_sequence
        self.max_sequences = max_sequences
        self.sequences = _names(sequences)
        self.frame_stride = max(1, frame_stride)
        self.process_sequence = process_sequence
        self.frames = {str(name) for name in frames or ()}
        self.enable_cache = enable_cache
        # catch a selection that names nothing
        if not self.process_sequence and not self.frames:
            raise ConfigError("no frames given, set dataset.frames or process_sequence true")
        self.store = MetaStore(self.layout, self.subset, enable_cache)

        self.sequence_modalities = MODALITIES.by_level(LEVEL_SEQUENCE, self.modalities)
        self.frame_modalities = MODALITIES.by_level(LEVEL_FRAME, self.modalities)

        self._index = self._build_index()

    # one row per served frame, as category, sequence, index and name
    def _build_index(self) -> list[tuple[str, str, int, str]]:
        from core.enumeration import enumerate_units
        from core.errors import DataError

        refs = enumerate_units(self.layout, self.subset, LEVEL_SEQUENCE, self.categories or None)
        if not refs:
            raise DataError(f"no sequences for subset {self.subset!r} under {self.layout.root}")

        index: list[tuple[str, str, int, str]] = []
        n_seq = 0
        for ref in refs:
            # asked for by name, so the others are never opened
            if self.sequences and ref.name not in self.sequences:
                continue
            if self.max_sequences and n_seq >= self.max_sequences:
                break
            n_seq += 1
            entries = meta_io.frames(self.store.sequence_file(ref.category, ref.name))
            picked = list(enumerate(entries))
            if self.process_sequence:
                picked = picked[:: self.frame_stride]
            else:
                picked = [(i, e) for i, e in picked if (e.get("name") or str(i)) in self.frames]
            if self.max_frames_per_sequence:
                picked = picked[: self.max_frames_per_sequence]
            index += [(ref.category, ref.name, i, e.get("name") or str(i)) for i, e in picked]

        # catch an unknown frame name
        if not self.process_sequence:
            missing = sorted(self.frames - {name for _, _, _, name in index})
            if missing:
                raise ConfigError(f"no frame {missing} in subset {self.subset!r}")

        return index[: self.max_samples] if self.max_samples > 0 else index

    def __len__(self) -> int:
        return len(self._index)

    # one frame with its modalities loaded
    def __getitem__(self, idx: int) -> dict[str, Any]:
        category, sequence, frame_index, name = self._index[idx]
        seq_meta = self.store.sequence_file(category, sequence)
        frame = meta_io.frame_entry(seq_meta, frame_index)

        sample: dict[str, Any] = {
            "category": category,
            "name": name,
            "sequence": sequence,
            "frame_index": frame_index,
            "subset": self.subset,
            "index": idx,
        }
        for modality in self.frame_modalities:
            sample[modality] = self.load_modality(frame, modality)
        for modality in self.sequence_modalities:
            sample[modality] = self.load_modality(seq_meta, modality)
        if self.include_meta:
            sample["meta"] = frame
            sample["sequence_meta"] = seq_meta
        return self.transform(sample) if self.transform else sample

    # the categories the index covers
    def get_categories(self) -> list[str]:
        return sorted({c for c, _, _, _ in self._index})

    # the sequences the index covers
    def get_sequences(self) -> list[str]:
        return sorted({s for _, s, _, _ in self._index})

    # the frame names served for one sequence, in order
    def frame_names(self, sequence: str) -> list[str]:
        return [name for _, s, _, name in self._index if s == sequence]

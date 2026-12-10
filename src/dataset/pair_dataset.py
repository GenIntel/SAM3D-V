"""
The pair dataset: one item per relational record.

Relational annotations are not about one sample but a tuple of them, so they live
in their own tree (``<root>/pairs/<subset>/<category>.yaml``) and reference their
endpoints by ``(category, name)`` — plus ``sequence`` when the endpoint is a frame
of a video — never by index into some ordering, never by absolute path, so they
stay valid when samples are added, removed or filtered.

That optional ``sequence`` field is the whole video change here, and it is what
makes the two interesting cases expressible: **intra-sequence** view pairs (same
sequence, two frames, known relative pose — CO3D's actual use) and
**cross-sequence** pairs (two instances of a category).

Each endpoint is resolved through the *shared* metadata store, so pairs, singles
and video frames can never disagree about how a modality is loaded. Modalities
are prefixed per endpoint: ``src_<modality>`` / ``trg_<modality>``.
"""

from typing import Any

from core.base_dataset import DATASETS, BaseDataset
from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE, MODALITIES
from dataset.resolve import MetaStore

SIDES = ("src", "trg")


@DATASETS.register("pair", "pairs")
class PairDataset(BaseDataset):
    """Serve pairs, loading the requested modalities for both endpoints."""

    def __init__(self, *args, max_pairs: int = 0, enable_cache: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_pairs = max_pairs
        self.enable_cache = enable_cache
        self.store = MetaStore(self.layout, self.subset, enable_cache)
        self.sequence_modalities = MODALITIES.by_level(LEVEL_SEQUENCE, self.modalities)
        self.frame_modalities = MODALITIES.by_level(LEVEL_FRAME, self.modalities)
        self._pairs = self._build_index()

    def _build_index(self) -> list[dict[str, Any]]:
        """Read the per-category pair files for this subset.

        A record is expected to carry at least
        ``{src: {category, name[, sequence]}, trg: {...}}`` plus whatever the
        annotation adds (matching keypoints, a relative transform, a similarity
        label, …).
        """
        from lib.helper import safe_load_yaml

        d = self.layout.pairs_dir(self.subset)
        if not d.is_dir():
            from core.errors import DataError

            raise DataError(f"no pair annotations at {d}")

        wanted = set(self.categories) if self.categories else None
        records: list[dict[str, Any]] = []
        for f in sorted(d.glob(f"*{self.layout.meta_suffix}")):
            if f.name.startswith("_") or (wanted and f.stem not in wanted):
                continue
            with open(f) as fh:
                payload = safe_load_yaml(fh) or {}
            items = payload.get("pairs", payload) if isinstance(payload, dict) else payload
            for rec in items or []:
                rec.setdefault("category", f.stem)
                records.append(rec)

        return records[: self.max_pairs] if self.max_pairs > 0 else records

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self._pairs[idx]
        sample: dict[str, Any] = {
            "category": rec.get("category"),
            "index": idx,
            "subset": self.subset,
            **{k: v for k, v in rec.items() if k not in SIDES},
        }
        for side in SIDES:
            end = rec[side]
            category = end.get("category", rec.get("category"))
            name = end["name"]
            # None for a still-image endpoint; a sequence id for a video frame.
            sequence = end.get("sequence")

            frame = self.store.frame(category, name, sequence)
            sample[f"{side}_name"] = name
            sample[f"{side}_category"] = category
            sample[f"{side}_sequence"] = sequence
            for modality in self.frame_modalities:
                sample[f"{side}_{modality}"] = self.load_modality(frame, modality)
            if self.sequence_modalities and sequence is not None:
                seq_meta = self.store.sequence_file(category, sequence)
                for modality in self.sequence_modalities:
                    sample[f"{side}_{modality}"] = self.load_modality(seq_meta, modality)
            if self.include_meta:
                sample[f"{side}_meta"] = frame
        return self.transform(sample) if self.transform else sample

    def get_categories(self) -> list[str]:
        return sorted({r.get("category") for r in self._pairs if r.get("category")})

    def is_intra_sequence(self, idx: int) -> bool:
        """True when both endpoints are frames of the same sequence.

        Intra- and cross-sequence pairs carry different supervision (known
        relative pose vs. none at all), so a loss or a task that treats them
        differently asks here rather than re-deriving it.
        """
        rec = self._pairs[idx]
        src, trg = rec["src"], rec["trg"]
        seq = src.get("sequence")
        return (
            seq is not None
            and seq == trg.get("sequence")
            and src.get("category", rec.get("category")) == trg.get("category", rec.get("category"))
        )

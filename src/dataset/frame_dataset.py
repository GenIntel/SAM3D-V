"""
The sample dataset: one item per metadata file.

This is the minimal reference implementation of the read path described in
``docs/ARCHITECTURE.md`` §2.3. It is generic — it knows about the layout and the
modality declaration, and about nothing else — so most projects extend it rather
than replace it.

Extension points, in the order you will need them: a project-specific
``__getitem__`` postprocess, a caching policy, and a consolidated metadata index
to replace the directory scan (see §1.6; at ~10k+ samples the scan is the
dominant startup cost).
"""

from typing import Any

from core import meta as meta_io
from core.base_dataset import DATASETS, BaseDataset


@DATASETS.register("sample", "meta", "frames")
class FrameDataset(BaseDataset):
    """Serve single samples with only the requested modalities loaded."""

    def __init__(
        self,
        *args,
        max_samples: int = 0,
        max_samples_per_category: int = 0,
        enable_cache: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.max_samples = max_samples
        self.max_samples_per_category = max_samples_per_category
        self.enable_cache = enable_cache
        self._meta_cache: dict[str, dict[str, Any]] = {}
        self._index = self._build_index()

    # ── index ────────────────────────────────────────────────────────────────

    def _build_index(self) -> list[tuple]:
        """``[(meta_path, category, name), ...]`` merged across both meta trees.

        Enumeration lives in :mod:`core.enumeration` so this cannot drift from
        what the preprocessors see — a dataset that silently omits every
        not-yet-promoted sample is indistinguishable from a small dataset.
        """
        from core.enumeration import enumerate_units
        from core.errors import DataError

        refs = enumerate_units(
            self.layout,
            self.subset,
            categories_filter=self.categories or None,
            max_per_category=self.max_samples_per_category,
        )
        if not refs:
            raise DataError(f"no samples found for subset {self.subset!r} under {self.layout.root}")

        index = [(r.path, r.category, r.name) for r in refs]
        return index[: self.max_samples] if self.max_samples > 0 else index

    # ── protocol ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta_path, category, name = self._index[idx]
        meta = self._meta(meta_path)

        sample: dict[str, Any] = {
            "category": category,
            "name": name,
            "subset": self.subset,
            "index": idx,
        }
        for modality in self.modalities:
            sample[modality] = self.load_modality(meta, modality)
        if self.include_meta:
            sample["meta"] = meta
        return self.transform(sample) if self.transform else sample

    def get_categories(self) -> list[str]:
        return sorted({c for _, c, _ in self._index})

    def _meta(self, path) -> dict[str, Any]:
        key = str(path)
        if self.enable_cache and key in self._meta_cache:
            return self._meta_cache[key]
        data = meta_io.load_meta(path)
        if self.enable_cache:
            self._meta_cache[key] = data
        return data

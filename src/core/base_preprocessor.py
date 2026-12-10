"""
Abstract base class + registry for modality preprocessors.

A *preprocessor* is one stage of the preprocessing DAG: it turns raw source data
(or already-produced modalities) into one modality's payloads, and records them
in the per-sample metadata. Stages share one execution contract:

* **idempotent** — samples already flagged ``processed`` are skipped unless
  ``force``; crash-resume is therefore free;
* **per-sample atomic** — payload first, metadata record second (see
  :func:`core.meta.set_modality`);
* **shardable** — ``(categories, start_idx, end_idx)`` split the work with no
  coordination, because each sample owns its own metadata file;
* **configured** — parameters come from ``preprocess.<modality>`` in the dataset
  config and are echoed into the modality record as provenance.

Concrete stages register with ``@PREPROCESSORS.register("<modality>")`` and
implement :meth:`process_sample` (or override :meth:`preprocess` outright when a
stage is inherently batched, e.g. one model call over a whole category).
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from core import meta as meta_io
from core.config_utils import declared_params, section, strict_kwargs

if TYPE_CHECKING:
    from core.enumeration import UnitRef
from core.layout import Layout
from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE, MODALITIES
from core.registry import Registry

#: Single registry instance for all preprocessors (modality name -> class).
PREPROCESSORS = Registry("preprocessor")


class BasePreprocessor(ABC):
    """Base class for modality preprocessing."""

    #: Canonical registry name; set by ``@PREPROCESSORS.register(...)``.
    name: Optional[str] = None

    #: The modality this stage writes, when it differs from the registry name.
    #: One modality often has two producers — the same segmenter applied to a
    #: folder of stills and to the frames of a video are different *iterations*
    #: of identical *work* — and both must write ``mask``. The registry name
    #: identifies the stage; :attr:`produces` identifies the modality. Which one
    #: a dataset uses is a config choice (``preprocess.<modality>.stage``).
    produces: Optional[str] = None

    #: Modalities that must exist before this stage can run. Leave empty to
    #: inherit the declaration in ``src/declarations.py`` (rule: declare once);
    #: set it only to *override* the declaration for this stage.
    requires: Tuple[str, ...] = ()

    #: Variant this stage writes under (variant-keyed modalities only). Usually
    #: derived from config — e.g. the name of the model that produced the payload.
    variant: Optional[str] = None

    #: Extension of the payloads this stage writes.
    ext: str = ""

    #: Which metadata tree this stage iterates: ``"frame"`` (one file per still)
    #: or ``"sequence"`` (one file per video). See :class:`BaseSequencePreprocessor`.
    level: str = LEVEL_FRAME

    def __init__(self, layout: Layout, subset: str, *, force: bool = False,
                 categories: Optional[List[str]] = None,
                 start_idx: int = 0, end_idx: int = -1,
                 variant: Optional[str] = None, workers: int = 1,
                 sequences: Optional[Dict[str, List[str]]] = None, **_ignored):
        self.layout = layout
        self.subset = subset
        self.force = force
        self.categories = list(categories or [])
        self.start_idx = start_idx
        self.end_idx = end_idx
        # sequences produced at once; each owns its own metadata and output file
        self.workers = max(1, int(workers))
        # the sequences this stage builds; naming any of them excludes everything else
        self.sequences = {k: {str(n) for n in v} for k, v in (sequences or {}).items()}
        # `variant` is a standard, config-settable field of every stage: which
        # production of a variant-keyed modality this run writes. It must be an
        # explicit parameter, not something `**_ignored` swallows.
        if variant is not None:
            self.variant = variant

    @property
    def modality(self) -> str:
        """The modality this stage writes (:attr:`produces`, else the stage name)."""
        return self.produces or self.name

    # ── sample iteration ─────────────────────────────────────────────────────

    def units(self) -> List["UnitRef"]:
        """Metadata units this run should touch, sharded by ``start/end_idx``.

        Merged across both trees by :mod:`core.enumeration` — a stage must see
        every sample, not only the ones a previous stage already promoted.
        """
        from core.enumeration import enumerate_units
        from lib.helper import chunk

        if not any(self.layout.meta_tree(self.level, p).is_dir() for p in (True, False)):
            from core.errors import DataError
            raise DataError(
                f"no {self.level} metadata for subset {self.subset!r} under {self.layout.root}")

        refs = enumerate_units(self.layout, self.subset, self.level,
                               self.categories or None)
        if self.sequences:
            refs = [r for r in refs if r.name in self.sequences.get(r.category, ())]
        return chunk(refs, self.start_idx, self.end_idx)

    def meta_files(self) -> List[Path]:
        """Just the paths of :meth:`units` (kept for callers that only need them)."""
        return [ref.path for ref in self.units()]

    def samples(self) -> Iterator[Tuple[Path, Dict[str, Any]]]:
        """Yield ``(meta_path, meta)`` for every unit in this shard."""
        for ref in self.units():
            yield ref.path, meta_io.load_meta(ref.path)

    # ── writing ──────────────────────────────────────────────────────────────

    def output_path(self, category: str, sample_name: str,
                    sequence: Optional[str] = None) -> Tuple[Path, Path]:
        """``(absolute, root-relative)`` payload path for one unit.

        ``sequence`` inserts the extra directory level for a frame inside a video;
        omit it for a still, or for a sequence-level payload (pass the sequence id
        as ``sample_name``).
        """
        rel = self.layout.payload_rpath(
            self.modality, self.subset, category, sample_name, self.ext, self.variant,
            sequence=sequence)
        return self.layout.root / rel, rel

    def commit(self, meta_path: Path, meta: Dict[str, Any], rel_path: Path,
               **provenance) -> Path:
        """Record the produced payload and persist the metadata.

        Call this **after** the payload file exists. Promotes the metadata file
        from the bootstrap tree to the processed tree on first write, so a botched
        run is undone by deleting one directory.
        """
        meta_io.set_modality(meta, self.modality, rel_path, self.variant, **provenance)
        target = self.processed_meta_path(meta_path)
        meta_io.save_meta(target, meta)
        return target

    def processed_meta_path(self, meta_path: Path) -> Path:
        """Where this metadata file belongs once it carries a modality record."""
        base_root = self.layout.meta_tree(self.level, processed=False)
        try:
            rel = meta_path.relative_to(base_root)
        except ValueError:
            return meta_path  # already in the processed tree
        return self.layout.meta_tree(self.level, processed=True) / rel

    def needs_work(self, meta: Dict[str, Any]) -> bool:
        """False when this sample is already done and ``force`` is not set."""
        if self.force:
            return True
        return not meta_io.is_processed(meta, self.modality, self.variant)

    def prerequisites(self) -> Tuple[str, ...]:
        """Effective input modalities: the class override, else the declaration."""
        from core.modalities import MODALITIES

        return tuple(self.requires) or tuple(MODALITIES.requires(self.modality))

    def missing_prerequisites(self, meta: Dict[str, Any]) -> List[str]:
        """Input modalities this sample does not have yet.

        Checked per sample rather than per stage: real datasets are partially
        processed all the time, and one sample without a mask must not abort a
        run over ten thousand that have one.
        """
        # `any_processed`: a stage needs its input to *exist*; which variant of it
        # to consume is the stage's own configuration, not a prerequisite question.
        return [m for m in self.prerequisites() if not meta_io.any_processed(meta, m)]

    # ── run ──────────────────────────────────────────────────────────────────

    def preprocess(self) -> int:
        """Produce this modality for every sample in the shard; return the count.

        The default is the idempotent per-sample loop. Override for stages that
        are inherently batched (one model call per category, one pass over a
        source archive), keeping the same contract.
        """
        done, blocked = 0, 0
        for meta_path, meta in self.samples():
            if not self.needs_work(meta):
                continue
            if self.missing_prerequisites(meta):
                blocked += 1
                continue
            if self.process_sample(meta_path, meta):
                done += 1
        if blocked:
            import warnings

            warnings.warn(
                f"stage {self.name!r}: {blocked} sample(s) skipped — inputs "
                f"{list(self.prerequisites())} not produced yet")
        return done

    @abstractmethod
    def process_sample(self, meta_path: Path, meta: Dict[str, Any]) -> bool:
        """Produce this modality for one sample.

        Write the payload, then call :meth:`commit`. Return True when something
        was written, False when the sample was skipped (missing input, no object,
        …) — skipping must never raise, or one bad sample kills a cluster job.
        """
        raise NotImplementedError

    # ── construction ─────────────────────────────────────────────────────────

    #: Keys of the modality block that select or annotate the stage rather than
    #: parameterise it, and so are never forwarded to ``__init__``.
    CONFIG_META_KEYS = ("stage", "enabled")

    @classmethod
    def config_key(cls) -> str:
        """Config block this stage reads: the **modality**, not the stage name.

        A stage is selected by ``preprocess.<modality>.stage``, so its parameters
        must come from that same ``preprocess.<modality>`` block. Reading
        ``preprocess.<stage-name>`` instead means a configured alternate producer
        silently runs on defaults — the config is right there in the file and has
        no effect.
        """
        return cls.produces or cls.name

    @classmethod
    def stage_config(cls, cfg) -> Dict[str, Any]:
        """This stage's own config block: ``preprocess.<modality>`` as a dict."""
        return section(cfg, "preprocess", cls.config_key())

    @classmethod
    def resolve_params(cls, stage: Dict[str, Any], cfg) -> Dict[str, Any]:
        """Hook: coerce/augment the stage block before construction (pass-through)."""
        return dict(stage)

    #: Run parameters every stage must accept, because the CLI always supplies
    #: them. A stage that cannot receive `force` silently ignores `--force`.
    RUN_PARAMS = ("layout", "subset", "force", "categories",
                  "start_idx", "end_idx", "variant")

    @classmethod
    def check_signature(cls) -> None:
        """Fail loudly if this stage cannot receive the standard run parameters.

        A subclass is expected to end its ``__init__`` with ``**kwargs`` and
        forward to ``super()``. One written with a closed signature instead still
        *runs* — and silently ignores ``--force``, ``--start/--end`` and
        ``--category``, because those are filtered out as keys it does not accept.
        A flag that appears to do nothing is a much worse failure than a startup
        error, so this is checked rather than documented.
        """
        missing = [p for p in cls.RUN_PARAMS if p not in declared_params(cls)]
        if missing:
            from core.errors import ContractError
            raise ContractError(
                f"preprocessor {cls.__name__} cannot accept run parameter(s) {missing}: "
                f"end its __init__ with **kwargs and forward to super().__init__()")

    @classmethod
    def from_config(cls, cfg, **common) -> "BasePreprocessor":
        """Build from the modality's config block plus the caller's run parameters.

        Unknown keys in the block are rejected (a misspelled stage parameter is
        always a mistake); the shared run parameters in ``common`` stay lenient
        and win over the block.
        """
        cls.check_signature()
        params = cls.resolve_params(cls.stage_config(cfg), cfg)
        common.setdefault("layout", Layout.from_config(cfg))
        return cls(**strict_kwargs(
            cls, params, common,
            where=f"preprocess.{cls.config_key()}", ignore=cls.CONFIG_META_KEYS))


class BaseSequencePreprocessor(BasePreprocessor):
    """Base class for stages that iterate **sequences** instead of stills.

    The execution contract is the frame contract, with the unit shifted one level
    up and two consequences that must be respected:

    * **Idempotence stays at frame granularity.** A killed job over a 200-frame
      CO3D sequence resumes mid-sequence; it does not restart it. Per-frame
      records are what make that possible.
    * **The write unit is the sequence.** All of a sequence's frame records live
      in one file, so the file is saved once per sequence rather than once per
      frame. Two shards touching different frames of the same sequence would
      clobber each other's records — therefore **shard by sequence**, never by
      frame. ``start_idx``/``end_idx`` already index sequence files, so the
      default sharding is correct; do not add a frame-level split.

    Subclasses implement :meth:`process_frame` (frame-level modality) and/or
    :meth:`process_sequence` (sequence-level modality, e.g. a point cloud).
    """

    level = LEVEL_SEQUENCE

    def preprocess(self) -> int:
        """Produce this modality across sequences; return the number of units done.

        Counts *frames* for a frame-level modality and *sequences* for a
        sequence-level one, which is what the caller wants to see either way.
        """
        is_sequence_level = MODALITIES.level_of(self.modality) == LEVEL_SEQUENCE
        samples = list(self.samples())
        workers = min(self.workers, len(samples))

        def one(sample):
            return self._one_sequence(*sample, is_sequence_level)

        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(workers) as pool:
                counts = list(pool.map(one, samples))
        else:
            counts = [one(sample) for sample in samples]
        produced = sum(c[0] for c in counts)
        blocked = sum(c[1] for c in counts)

        if blocked:
            import warnings

            warnings.warn(
                f"stage {self.name!r}: {blocked} unit(s) skipped — inputs "
                f"{list(self.prerequisites())} not produced yet")
        return produced

    def _one_sequence(self, seq_path: Path, seq_meta: Dict[str, Any],
                      is_sequence_level: bool) -> Tuple[int, int]:
        """One sequence's payloads, as ``(produced, blocked)``."""
        category = seq_meta.get("category") or seq_path.parent.name
        sequence = seq_meta.get("name") or seq_path.stem
        produced, blocked, dirty = 0, 0, False

        if is_sequence_level:
            if self.needs_work(seq_meta):
                if self.missing_prerequisites(seq_meta):
                    blocked += 1
                elif self.process_sequence(seq_path, seq_meta, category, sequence):
                    produced += 1
                    dirty = True
        else:
            for index, frame in meta_io.iter_frames(seq_meta):
                if not self.needs_work(frame):
                    continue
                if self.missing_prerequisites(frame):
                    blocked += 1
                    continue
                if self.process_frame(seq_meta, index, frame, category, sequence):
                    produced += 1
                    dirty = True

        if dirty:
            # One write per sequence: the payloads are already on disk, so a
            # crash before this line costs recomputation, never consistency.
            self.save_sequence(seq_path, seq_meta)
        return produced, blocked

    def frame_output_path(self, category: str, sequence: str,
                          frame_name: str) -> Tuple[Path, Path]:
        """``(absolute, root-relative)`` payload path for one frame of a video."""
        return self.output_path(category, frame_name, sequence=sequence)

    def sequence_output_path(self, category: str, sequence: str) -> Tuple[Path, Path]:
        """``(absolute, root-relative)`` payload path for a sequence-level payload."""
        return self.output_path(category, sequence)

    def record_frame(self, seq_meta: Dict[str, Any], index: int, rel_path: Path,
                     **provenance) -> None:
        """Record a frame payload in memory; :meth:`preprocess` persists the file."""
        meta_io.set_frame_modality(
            seq_meta, index, self.modality, rel_path, self.variant, **provenance)

    def record_sequence(self, seq_meta: Dict[str, Any], rel_path: Path,
                        **provenance) -> None:
        """Record a sequence-level payload in memory."""
        meta_io.set_modality(seq_meta, self.modality, rel_path, self.variant, **provenance)

    def save_sequence(self, seq_path: Path, seq_meta: Dict[str, Any]) -> Path:
        """Persist the sequence file, promoting it to the processed tree."""
        target = self.processed_meta_path(seq_path)
        meta_io.save_meta(target, seq_meta)
        return target

    # ── what subclasses implement ────────────────────────────────────────────

    def process_frame(self, seq_meta: Dict[str, Any], index: int,
                      frame: Dict[str, Any], category: str, sequence: str) -> bool:
        """Produce this modality for one frame of a sequence.

        Write the payload, then call :meth:`record_frame`. Return True when
        something was written.
        """
        raise NotImplementedError(
            f"{type(self).__name__} produces a frame-level modality: implement process_frame()")

    def process_sequence(self, seq_path: Path, seq_meta: Dict[str, Any],
                         category: str, sequence: str) -> bool:
        """Produce this modality once for the whole sequence (point cloud, …).

        Write the payload, then call :meth:`record_sequence`. Return True when
        something was written.
        """
        raise NotImplementedError(
            f"{type(self).__name__} produces a sequence-level modality: "
            f"implement process_sequence()")

    def process_sample(self, meta_path: Path, meta: Dict[str, Any]) -> bool:
        """Not used at sequence level — :meth:`preprocess` dispatches per frame."""
        raise NotImplementedError

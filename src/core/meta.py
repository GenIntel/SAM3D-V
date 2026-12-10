"""
Read/write access to the metadata files.

Metadata is the **source of truth** of the data axis, in two flavours that share
one schema:

* ``meta/frames/…/<name>.yaml`` — one file per still image;
* ``meta/sequences/…/<sequence>.yaml`` — one file per video / multi-view capture,
  carrying sequence-level blocks **plus** an ordered ``frames:`` list whose
  entries have the very same three blocks at frame level.

One file per *sequence* rather than per frame is a deliberate scaling decision:
CO3D is ~19k sequences and ~1.5M frames, and 1.5M small YAMLs is a filesystem
problem before it is a parsing problem. See ``docs/ARCHITECTURE.md`` §1.5.

Because a frame entry is itself a dict with a ``modalities:`` key, **every record
function below works unchanged at either level** — pass a frame metadata dict, a
sequence metadata dict, or one entry of a ``frames:`` list. There is no second
copy of the variant-resolution logic, which is exactly the drift the modality
declaration exists to prevent.

The schema, at either level:

.. code-block:: yaml

    name: <name>                 # identity
    category: <category>
    subset: <subset>

    <annotation_key>: <value>    # intrinsic annotation (project schema)

    modalities:                  # what has been produced  (framework contract)
      <flat_modality>:   {rpath: ..., processed: true, <provenance>: ...}
      <variant_modality>:
        <variant>:       {rpath: ..., processed: true, <provenance>: ...}

and a sequence file adds one block on top:

.. code-block:: yaml

    name: <sequence>
    category: <category>
    subset: <subset>

    modalities:                  # SEQUENCE-level payloads (point cloud, trajectory)
      <modality>: {rpath: ..., processed: true}

    frames:                      # ordered; index into this list identifies a frame
      - name: <frame>
        <annotation_key>: <value>
        modalities:              # FRAME-level payloads
          <modality>: {rpath: ..., processed: true}

Only the ``modalities`` block is prescribed by the framework, and only these
functions may write it. Two rules hold everywhere:

* ``rpath`` is **relative to the dataset root** — never absolute;
* ``processed: true`` is written **after** the payload file exists, so a crashed
  run leaves an absent record rather than a dangling reference. This is what
  makes preprocessing idempotent and resumable.
"""
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import yaml

from core.modalities import MODALITIES

MODALITIES_KEY = "modalities"
RPATH_KEY = "rpath"
PROCESSED_KEY = "processed"
FRAMES_KEY = "frames"


# ── file IO ──────────────────────────────────────────────────────────────────

def load_meta(path: Path) -> Dict[str, Any]:
    """Read a metadata file (returns ``{}`` for an unreadable/empty file)."""
    from lib.helper import safe_load_yaml

    with open(path, "r") as f:
        data = safe_load_yaml(f)
    return data if isinstance(data, dict) else {}


def save_meta(path: Path, data: Dict[str, Any]) -> Path:
    """Write a metadata file atomically, preserving key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    tmp.replace(path)
    return path


# ── modality records ─────────────────────────────────────────────────────────

def _record(meta: Dict[str, Any], modality: str,
            variant: Optional[str]) -> Optional[Dict[str, Any]]:
    """The leaf record for ``(modality, variant)``, or None when not produced.

    Variant selection: an explicit ``variant`` wins; for a variant-keyed modality
    with exactly one production and no pin, that one is used.

    With **several** productions and no pin this raises. "Nothing was produced"
    and "you did not say which production" are different failures, and returning
    None for both is the split that lets one part of the framework consider a
    sample done while another considers it unavailable. Picking the first would
    be worse still: results would depend on dict ordering.
    """
    block = meta.get(MODALITIES_KEY, {}).get(modality)
    if not isinstance(block, dict):
        return None
    if not MODALITIES.is_variant_keyed(modality):
        return block if RPATH_KEY in block else None
    if variant is not None:
        sub = block.get(variant)
        return sub if isinstance(sub, dict) else None
    subs = {k: v for k, v in block.items() if isinstance(v, dict) and RPATH_KEY in v}
    if len(subs) > 1:
        from core.errors import ConfigError
        raise ConfigError(
            f"modality {modality!r} has variants {sorted(subs)} and none is pinned; "
            f"set '{modality}_type' in the dataset config")
    return next(iter(subs.values()), None)


def is_processed(meta: Dict[str, Any], modality: str,
                 variant: Optional[str] = None) -> bool:
    """True if the modality (or the given variant) has been produced.

    Raises on an unpinned variant-keyed modality with several productions — same
    rule as :func:`rpath`, so the two can never disagree about a sample.
    """
    rec = _record(meta, modality, variant)
    return bool(rec and rec.get(PROCESSED_KEY, False))


def any_processed(meta: Dict[str, Any], modality: str) -> bool:
    """True if *some* production of ``modality`` exists (never raises).

    For reporting and diagnostics ("what does this dataset contain"), not for
    deciding whether a sample can be read.
    """
    block = meta.get(MODALITIES_KEY, {}).get(modality)
    if not isinstance(block, dict):
        return False
    if not MODALITIES.is_variant_keyed(modality):
        return bool(block.get(PROCESSED_KEY, False))
    return any(isinstance(v, dict) and v.get(PROCESSED_KEY, False)
               for v in block.values())


def rpath(meta: Dict[str, Any], modality: str,
          variant: Optional[str] = None) -> Optional[Path]:
    """Root-relative payload path, or None when not produced."""
    rec = _record(meta, modality, variant)
    if rec is None or not rec.get(PROCESSED_KEY, False):
        return None
    return _as_path(rec.get(RPATH_KEY))


def provenance(meta: Dict[str, Any], modality: str,
               variant: Optional[str] = None) -> Dict[str, Any]:
    """The record minus ``rpath``/``processed``: how this payload was produced."""
    rec = _record(meta, modality, variant) or {}
    return {k: v for k, v in rec.items() if k not in (RPATH_KEY, PROCESSED_KEY)}


def variants(meta: Dict[str, Any], modality: str) -> List[str]:
    """Variant keys present for a variant-keyed modality."""
    block = meta.get(MODALITIES_KEY, {}).get(modality)
    if not isinstance(block, dict) or not MODALITIES.is_variant_keyed(modality):
        return []
    return sorted(k for k, v in block.items() if isinstance(v, dict) and RPATH_KEY in v)


def set_modality(meta: Dict[str, Any], modality: str, rel_path: Path,
                 variant: Optional[str] = None, **prov) -> Dict[str, Any]:
    """Write the completion record for one modality (in-place, returns ``meta``).

    Call this **after** the payload is on disk. ``prov`` is free-form provenance
    (model, checkpoint, resolution, hyper-parameters, quality metrics) and is
    stored next to the artifact it describes so a payload is never orphaned from
    the settings that made it.
    """
    record = {RPATH_KEY: str(rel_path), PROCESSED_KEY: True, **prov}
    block = meta.setdefault(MODALITIES_KEY, {})
    if MODALITIES.is_variant_keyed(modality):
        if variant is None:
            from core.errors import ContractError
            raise ContractError(
                f"modality {modality!r} is variant-keyed: a variant is required"
            )
        block.setdefault(modality, {})[variant] = record
    else:
        block[modality] = record
    return meta


def drop_modality(meta: Dict[str, Any], modality: str,
                  variant: Optional[str] = None) -> Dict[str, Any]:
    """Remove a modality record (in-place) — used by ``--force`` reprocessing."""
    block = meta.get(MODALITIES_KEY, {})
    if variant is not None and isinstance(block.get(modality), dict):
        block[modality].pop(variant, None)
        if not block[modality]:
            block.pop(modality, None)
    else:
        block.pop(modality, None)
    return meta


# ── sequences ────────────────────────────────────────────────────────────────
#
# Thin accessors over the `frames:` list. They locate the right dict; the record
# functions above then operate on it unchanged — a frame entry *is* a
# modality-carrying dict, so nothing here re-implements variant resolution.

def frames(seq_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The ordered frame entries of a sequence (empty for a non-sequence file)."""
    items = seq_meta.get(FRAMES_KEY)
    return items if isinstance(items, list) else []


def n_frames(seq_meta: Dict[str, Any]) -> int:
    return len(frames(seq_meta))


def frame_entry(seq_meta: Dict[str, Any], index: int) -> Dict[str, Any]:
    """The frame entry at ``index``. Raises :class:`IndexError` when out of range."""
    return frames(seq_meta)[index]


def find_frame(seq_meta: Dict[str, Any],
               name: str) -> Optional[Tuple[int, Dict[str, Any]]]:
    """``(index, entry)`` for the frame called ``name``, or None.

    Frames are addressed by **name** across files (a pair annotation, a task
    record) and by **index** within one file. Name is the stable id: inserting a
    dropped frame must not silently renumber every reference to the sequence.
    """
    for i, entry in enumerate(frames(seq_meta)):
        if entry.get("name") == name:
            return i, entry
    return None


def iter_frames(seq_meta: Dict[str, Any]) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """``(index, entry)`` over the sequence, in order."""
    return enumerate(frames(seq_meta))


def set_frame_modality(seq_meta: Dict[str, Any], index: int, modality: str,
                       rel_path: Path, variant: Optional[str] = None,
                       **prov) -> Dict[str, Any]:
    """Record a frame-level payload inside a sequence file (in-place).

    Returns the sequence metadata, not the frame entry, because the caller has to
    persist the whole file: the sequence — not the frame — is the write unit, and
    therefore also the sharding unit (see
    :class:`core.base_preprocessor.BaseSequencePreprocessor`).
    """
    set_modality(frame_entry(seq_meta, index), modality, rel_path, variant, **prov)
    return seq_meta


def frame_progress(seq_meta: Dict[str, Any], modality: str,
                   variant: Optional[str] = None) -> Tuple[int, int]:
    """``(produced, total)`` frames for one modality — resumability at a glance."""
    entries = frames(seq_meta)
    return sum(is_processed(e, modality, variant) for e in entries), len(entries)


def _as_path(value: Any) -> Optional[Path]:
    """Coerce a stored path value (str / list of parts / os.PathLike) to Path."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return Path(*value)
    if isinstance(value, str):
        return Path(value)
    if hasattr(value, "__fspath__"):
        return Path(value)
    return None

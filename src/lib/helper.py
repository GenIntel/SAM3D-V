"""
Generic helpers with no framework knowledge.

``lib`` must never import from ``core`` or from a plugin package — the dependency
runs one way only. Anything that both a task and a reporter need (a metric, a
coordinate conversion, an IO helper) belongs here rather than on a base class:
base classes define contracts, not utilities.
"""
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Sequence, TypeVar

import yaml

T = TypeVar("T")


class _CustomSafeLoader(yaml.SafeLoader):
    """``SafeLoader`` that also accepts ``pathlib`` objects written by ``yaml.dump``.

    Metadata written with ``yaml.dump`` (rather than ``safe_dump``) serialises a
    ``PosixPath`` as ``!!python/object/apply:pathlib.PosixPath``. Older data
    carries those; refusing to read it is not an option, loading arbitrary Python
    objects is not either. This accepts exactly the path constructors.
    """


def _construct_path(loader, node):
    args = loader.construct_sequence(node, deep=True)
    return Path(*args)


for _tag in ("tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
             "tag:yaml.org,2002:python/object/apply:pathlib.WindowsPath",
             "tag:yaml.org,2002:python/object/apply:pathlib.PurePosixPath"):
    _CustomSafeLoader.add_constructor(_tag, _construct_path)


def safe_load_yaml(stream) -> Any:
    """``yaml.safe_load`` extended to accept serialized ``pathlib`` paths."""
    return yaml.load(stream, Loader=_CustomSafeLoader)


def chunk(seq: Sequence[T], start: int = 0, end: int = -1) -> List[T]:
    """Shard helper: ``seq[start:end]`` with ``end < 0`` meaning "to the end".

    Every preprocessing stage takes ``(start_idx, end_idx)`` so a cluster array
    job can split work with no coordination.
    """
    return list(seq[start: (end if end >= 0 else len(seq))])


def batched(it: Iterable[T], n: int) -> Iterator[List[T]]:
    """Yield ``it`` in lists of at most ``n``."""
    buf: List[T] = []
    for item in it:
        buf.append(item)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf

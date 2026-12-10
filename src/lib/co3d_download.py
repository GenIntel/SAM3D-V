"""
CO3D download wrapper.

Downloads the CO3D dataset from the upstream repository, using its given downloader and link list.
Also fetches single sequences out of the full category archives, which the upstream downloader
cannot do, by reading the archives over http range requests.

Example usage can be seen in the download verb of src/cli.py
"""

import gzip
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# upstream layout
_SCRIPT = Path("co3d") / "download_dataset.py"
_LINKS = Path("co3d") / "links.json"
# every category ships its annotations in the first archive
_META_ARCHIVE = 0
# how much of an archive is read at once
_CHUNK = 1 << 20
# how much a range request fetches ahead, so small files share one
_WINDOW = 16 << 20
# connections an archive is read over
_WORKERS = 16
# minimum bytes a worker is given
_PER_WORKER = 32 << 20


# resolves the downloader and the link list
def _resolve_repo(repo):
    repo = Path(repo)
    script, links = repo / _SCRIPT, repo / _LINKS
    if not script.is_file() or not links.is_file():
        raise FileNotFoundError(
            f"no co3d clone at {repo.resolve()}. Clone it with:\n"
            f"  git clone --depth 1 https://github.com/facebookresearch/co3d.git {repo}"
        )
    return script, links


# lists the categories the link list offers to be tuned against real names
def available_categories(repo, single_sequence_subset=True):
    _, links = _resolve_repo(repo)
    subset = "singlesequence" if single_sequence_subset else "full"
    with open(links) as f:
        categories = json.load(f)[subset]
    return sorted(c for c in categories if c.upper() != "METADATA")


# runs the upstream downloader for the requested categories
def download_co3d(
    repo,
    download_folder,
    categories=None,
    single_sequence_subset=True,
    n_download_workers=4,
    n_extract_workers=4,
    checksum_check=True,
    clear_archives_after_unpacking=True,
    dry_run=False,
):
    script, _ = _resolve_repo(repo)

    # catch typo before download
    if categories:
        known = available_categories(repo, single_sequence_subset)
        unknown = [c for c in categories if c not in known]
        if unknown:
            raise ValueError(f"unknown categories {unknown}, available: {known}")

    # prepare download folder
    folder = Path(download_folder)
    folder.mkdir(parents=True, exist_ok=True)

    # prepare command
    command = [
        sys.executable,
        str(script),
        "--download_folder",
        str(folder),
        "--n_download_workers",
        str(n_download_workers),
        "--n_extract_workers",
        str(n_extract_workers),
    ]
    if single_sequence_subset:
        command.append("--single_sequence_subset")
    if categories:
        command += ["--download_categories", ",".join(categories)]
    if not checksum_check:
        command.append("--no_checksum_check")
    if clear_archives_after_unpacking:
        command.append("--clear_archives_after_unpacking")

    if not dry_run:
        subprocess.run(command, check=True)  # run prepared command
    return command  # return the prepared command for dry run or logging


class RemoteFile(io.RawIOBase):
    """A seekable file over http range requests, so zipfile can read an archive in place."""

    def __init__(self, url, window=_WINDOW):
        self.url, self.pos, self.read_bytes, self.requests = url, 0, 0, 0
        # one window is kept, so the small files of one sequence share a request
        self.window, self.start, self.buffer = window, 0, b""
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            if response.headers.get("Accept-Ranges") != "bytes":
                raise ValueError(f"{url} serves no range requests")

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    # one range request, a server may answer short so keep asking
    def _fetch(self, start, length):
        out = bytearray()
        while len(out) < length:
            first = start + len(out)
            headers = {"Range": f"bytes={first}-{start + length - 1}"}
            with urllib.request.urlopen(
                urllib.request.Request(self.url, headers=headers), timeout=60
            ) as response:
                chunk = response.read()
            self.requests += 1
            if not chunk:
                break
            out += chunk
        self.read_bytes += len(out)
        return bytes(out)

    def read(self, size=-1):
        wanted = self.size - self.pos if size < 0 else min(size, self.size - self.pos)
        if wanted <= 0:
            return b""
        # refill when the read leaves the window
        if not (self.start <= self.pos and self.pos + wanted <= self.start + len(self.buffer)):
            length = min(max(wanted, self.window), self.size - self.pos)
            self.start, self.buffer = self.pos, self._fetch(self.pos, length)
        offset = self.pos - self.start
        out = self.buffer[offset : offset + wanted]
        self.pos += len(out)
        return out


# the archive urls of one category, full subset
def _archives(repo, category):
    _, links = _resolve_repo(repo)
    with open(links) as f:
        full = json.load(f)["full"]
    if category not in full:
        raise ValueError(f"unknown category {category!r}")
    return full[category]


# opens one archive for reading over the network
def _open_archive(url):
    return zipfile.ZipFile(RemoteFile(url))


# writes the index file the upstream downloader puts beside the categories
def _write_index(repo, folder):
    _, links = _resolve_repo(repo)
    with open(links) as f:
        full = json.load(f)["full"]
    url = full[{k.upper(): k for k in full}["METADATA"]][0]
    target = Path(folder) / url.rsplit("/", 1)[1]
    if not target.is_file():
        with urllib.request.urlopen(url, timeout=30) as response:
            target.write_bytes(response.read())


def sequence_index(repo, category):
    """Every sequence of a category that carries a point cloud, with its viewpoint quality."""
    archive = _open_archive(_archives(repo, category)[_META_ARCHIVE])
    annotations = json.loads(gzip.decompress(archive.read(f"{category}/sequence_annotations.jgz")))
    index = {}
    for entry in annotations:
        # a redacted sequence carries no cloud, so this drops the test split with it
        if not (entry.get("point_cloud") or {}).get("n_points", 0):
            continue
        quality = entry.get("viewpoint_quality_score") or 0.0
        index[entry["sequence_name"]] = 0.0 if quality != quality else float(quality)
    return index


def pick_sequences(index, count, skip=()):
    """The best sequences of a category, by viewpoint quality, name breaking a tie."""
    skip = set(skip)
    ranked = sorted(
        ((name, q) for name, q in index.items() if name not in skip),
        key=lambda item: (-item[1], item[0]),
    )
    return [name for name, _ in ranked[:count]]


# writes one archive member under the download folder
def _extract(archive, name, folder):
    target = Path(folder) / name
    # already fetched at the right size
    if target.is_file() and target.stat().st_size == archive.getinfo(name).file_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(name) as source, open(target, "wb") as sink:
        while chunk := source.read(_CHUNK):
            sink.write(chunk)


# one stretch of an archive, over its own connection
def _extract_slice(url, names, folder):
    archive = _open_archive(url)
    for name in names:
        _extract(archive, name, folder)


# members split into contiguous stretches
def _extract_members(archive, url, members, folder, workers):
    infos = sorted((archive.getinfo(name) for name in members), key=lambda i: i.header_offset)
    members = [info.filename for info in infos]
    workers = min(workers, sum(info.file_size for info in infos) // _PER_WORKER)
    if workers < 2 or len(members) < workers:
        for name in members:
            _extract(archive, name, folder)
        return
    width = -(-len(members) // workers)
    parts = [members[i : i + width] for i in range(0, len(members), width)]
    with ThreadPoolExecutor(len(parts)) as pool:
        for task in [pool.submit(_extract_slice, url, part, folder) for part in parts]:
            task.result()


def fetch_sequences(
    repo,
    download_folder,
    categories,
    per_category=10,
    skip=None,
    workers=_WORKERS,
    dry_run=False,
    echo=print,
):
    """Fetches the best sequences of each category out of the full archives, annotations too."""
    folder = Path(download_folder)
    skip = skip or {}
    picked = {}

    for category in categories:
        urls = _archives(repo, category)
        index = sequence_index(repo, category)
        names = pick_sequences(index, per_category, skip.get(category) or ())
        picked[category] = names
        echo(f"  {category}: {len(index)} sequences carry a cloud, taking {len(names)}")
        if dry_run:
            continue

        folder.mkdir(parents=True, exist_ok=True)
        _write_index(repo, folder)
        # the annotations every later stage reads live in the first archive
        meta = _open_archive(urls[_META_ARCHIVE])
        for name in meta.namelist():
            if not name.endswith("/"):
                _extract(meta, name, folder)

        # sequences already on disk
        found = {name for name in names if (folder / category / name).is_dir()}
        wanted = {f"{category}/{name}/" for name in names if name not in found}
        if found:
            echo(f"    {len(found)} already on disk, {len(wanted)} to fetch")
        for url in urls[_META_ARCHIVE + 1 :] if wanted else []:
            archive = _open_archive(url)
            members = [
                name
                for name in archive.namelist()
                if not name.endswith("/") and any(name.startswith(w) for w in wanted)
            ]
            if not members:
                continue
            _extract_members(archive, url, members, folder, workers)
            here = {name.split("/")[1] for name in members}
            found |= here
            echo(f"    {url.rsplit('/', 1)[1]}: {len(here)} sequences, {len(members)} files")

        missing = set(names) - found
        if missing:
            raise ValueError(f"{category}: no archive holds {sorted(missing)}")

    return picked

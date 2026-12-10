"""
Shared fixtures.

Two rules these fixtures exist to enforce:

* **Nothing generated lands in the source tree.** Configs are written to a temp
  directory and passed with ``--config-dir``. An earlier version of the smoke
  test wrote ``_smoke.yaml`` into the repo's own ``config/`` and cleaned up with a
  trap; the first cleanup that ran outside that trap deleted a real config file.
* **Discovery is strict.** A plugin that fails to import is tolerated at the CLI
  (a half-built project should still run ``doctor``) but must fail the tests.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session", autouse=True)
def _registries():
    from core.discovery import load_all_registries

    load_all_registries(strict=True)


@pytest.fixture
def frame_root(tmp_path) -> Path:
    """A still-image dataset: 2 categories, 3 samples, all in the bootstrap tree."""
    root = tmp_path / "frames_root"
    for category, names in {"alpha": ["a", "b"], "beta": ["c"]}.items():
        for name in names:
            _write_frame(root, category, name)
    return root


@pytest.fixture
def partial_root(tmp_path) -> Path:
    """A *partially preprocessed* dataset — the state that hid samples.

    4 samples in one category; only ``a`` has been promoted to the processed
    tree, so ``frames_processed/cat/`` exists while 3 samples still live in
    ``frames/cat/``.
    """
    root = tmp_path / "partial_root"
    for name in ("a", "b", "c", "d"):
        _write_frame(root, "cat", name, processed=(name == "a"))
    return root


@pytest.fixture
def video_root(tmp_path) -> Path:
    """A video dataset: 2 sequences x 3 frames, CO3D-shaped."""
    root = tmp_path / "video_root"
    for sequence in ("seq_a", "seq_b"):
        frames = []
        for i in range(1, 4):
            name = f"frame{i:06d}"
            rel = Path("rgb") / "test" / "hydrant" / sequence / f"{name}.jpg"
            _write_image(root / rel)
            frames.append(
                {"name": name, "modalities": {"rgb": {"rpath": str(rel), "processed": True}}}
            )
        _write_yaml(
            root / "meta" / "sequences" / "test" / "hydrant" / f"{sequence}.yaml",
            {
                "name": sequence,
                "category": "hydrant",
                "subset": "test",
                "modalities": {},
                "frames": frames,
            },
        )
    return root


@pytest.fixture
def co3d_raw(tmp_path) -> Path:
    """A raw CO3D tree: one dev sequence with payloads, one test sequence redacted."""
    root = tmp_path / "co3d_raw"
    frames, sequences = [], []
    for sequence, split, redacted in (("seq_dev", "dev", False), ("seq_test", "test", True)):
        frames += [_write_co3d_frame(root, "hydrant", sequence, i, redacted) for i in range(1, 4)]
        cloud = None
        if not redacted:
            _write_point_cloud(root / "hydrant" / sequence / "pointcloud.ply")
            cloud = {"path": f"hydrant/{sequence}/pointcloud.ply", "n_points": 8}
        sequences.append({"sequence_name": sequence, "category": "hydrant", "point_cloud": cloud})
        _write_json(
            root / "hydrant" / "set_lists" / f"set_lists_manyview_{split}_0.json",
            {"train": [[sequence, 1, ""]]},
        )

    _write_jgz(root / "hydrant" / "frame_annotations.jgz", frames)
    _write_jgz(root / "hydrant" / "sequence_annotations.jgz", sequences)
    return root


@pytest.fixture
def config_dir(tmp_path) -> Path:
    """An empty config tree OUTSIDE the repo. Never write configs into `config/`."""
    d = tmp_path / "config"
    for sub in ("datasets", "methods", "inference", "training"):
        (d / sub).mkdir(parents=True)
    return d


@pytest.fixture
def make_config(config_dir):
    """Write a config file into the temp tree and return its loader-relative name."""

    def _make(rel: str, payload: dict) -> str:
        path = config_dir / f"{rel}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.dump(payload, sort_keys=False))
        return rel

    return _make


@pytest.fixture
def load_cfg(config_dir):
    """Load a config from the temp tree the way the CLI does."""

    def _load(name: str, overrides=None):
        from lib.config import ConfigLoader

        return ConfigLoader(config_dir=str(config_dir)).load(name, overrides=overrides)

    return _load


#: Verbs that read a config tree; the introspection commands do not take one.
_CONFIG_AWARE = {"preprocess", "infer", "train", "visualize", "results", "config", "data"}


@pytest.fixture
def run_cli(config_dir):
    """Invoke the CLI in a subprocess, pinned to the temp config tree."""

    def _run(*args, expect_ok: bool = True) -> subprocess.CompletedProcess:
        cmd = [sys.executable, str(SRC / "cli.py"), *args]
        if args and args[0] in _CONFIG_AWARE:
            cmd += ["--config-dir", str(config_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if expect_ok and proc.returncode != 0:
            raise AssertionError(
                f"CLI failed: {' '.join(args)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc

    return _run


# ── builders ────────────────────────────────────────────────────────────────


def _write_image(path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 12), (40, 80, 120)).save(path)


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(payload, sort_keys=False))


def _write_json(path: Path, payload) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _write_jgz(path: Path, payload) -> None:
    import gzip
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(payload, f)


def _write_point_cloud(path: Path) -> None:
    import numpy as np
    import trimesh

    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.random.default_rng(0).normal(size=(8, 3))
    trimesh.PointCloud(points).export(str(path))


def _write_co3d_frame(
    root: Path, category: str, sequence: str, number: int, redacted: bool
) -> dict:
    """One frame on disk plus the annotation record naming it."""
    import numpy as np
    from PIL import Image

    name = f"frame{number:06d}"
    folder = root / category / sequence
    _write_image(folder / "images" / f"{name}.jpg")

    for sub in ("masks", "depth_masks"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
        mask = np.zeros((12, 16), np.uint8)
        mask[3:9, 4:12] = 255
        Image.fromarray(mask).save(folder / sub / f"{name}.png")

    # CO3D carries float16 depth inside a uint16 png
    depth = np.zeros((12, 16), np.float16) if redacted else np.full((12, 16), 2.5, np.float16)
    (folder / "depths").mkdir(parents=True, exist_ok=True)
    Image.fromarray(depth.view(np.uint16), mode="I;16").save(
        folder / "depths" / f"{name}.jpg.geometric.png"
    )

    return {
        "sequence_name": sequence,
        "frame_number": number,
        "image": {"path": f"{category}/{sequence}/images/{name}.jpg", "size": [12, 16]},
        "depth": {"scale_adjustment": 1.0},
        "viewpoint": {
            "intrinsics_format": "ndc_isotropic",
            "R": np.eye(3).tolist(),
            "T": [0.0, 0.0, float(number)],
            "focal_length": [2.0, 2.0],
            "principal_point": [0.0, 0.0],
        },
    }


def _write_frame(root: Path, category: str, name: str, processed: bool = False) -> None:
    rel = Path("rgb") / "test" / category / f"{name}.jpg"
    _write_image(root / rel)
    tree = "frames_processed" if processed else "frames"
    _write_yaml(
        root / "meta" / tree / "test" / category / f"{name}.yaml",
        {
            "name": name,
            "category": category,
            "subset": "test",
            "size": [12, 16],
            "modalities": {"rgb": {"rpath": str(rel), "processed": True}},
        },
    )

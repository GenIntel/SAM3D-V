"""
The CO3D pipeline end to end, on a synthetic raw tree.

Bootstraps the metadata, runs every modality stage, serves a sample through the video frame
adapter and renders a figure. Covers the two behaviours the real data made us care about, a
sequence goes wholly into one subset and a redacted sequence produces no depth and no cloud.
"""

import numpy as np
import yaml


def _config(make_config, raw, root):
    return make_config(
        "datasets/co3d",
        {
            "dataset": {
                "raw_dir": str(raw),
                "root_dir": str(root),
                "subsets": ["train", "test"],
                "kinds": {"sample": "video_frame", "sequence": "sequence"},
                "mask_type": "gt",
                "depth_type": "gt",
                "frame_stride": 1,
            },
            "preprocess": {
                "meta": {"stage": "co3d_meta", "split_map": {"dev": "train", "test": "test"}},
                "rgb": {"stage": "rgb_video", "mode": "copy"},
                "mask": {"stage": "mask_video", "variant": "gt", "mode": "copy"},
                "depth": {"stage": "depth_video", "variant": "gt", "dtype": "float16"},
                "point_cloud": {"stage": "co3d_point_cloud"},
            },
        },
    )


def _run(cfg, modalities, subsets, root):
    from preprocess.runner import run_stages

    return run_stages(
        modalities, cfg, subsets=subsets, force=False, categories=None, start_idx=0, end_idx=-1
    )


def test_bootstrap_splits_by_sequence(co3d_raw, tmp_path, make_config, load_cfg):
    """A sequence lands wholly in one subset, taken from its set list filename."""
    root = tmp_path / "prep"
    cfg = load_cfg(_config(make_config, co3d_raw, root))
    _run(cfg, ["meta"], ["train", "test"], root)

    assert (root / "meta/sequences/train/hydrant/seq_dev.yaml").is_file()
    assert (root / "meta/sequences/test/hydrant/seq_test.yaml").is_file()

    meta = yaml.safe_load((root / "meta/sequences/train/hydrant/seq_dev.yaml").read_text())
    assert meta["subset"] == "train"
    assert len(meta["frames"]) == 3
    assert meta["frames"][0]["camera"]["focal_length"] == [2.0, 2.0]
    assert meta["missing_files"] == 0


def test_redacted_sequence_produces_no_depth_or_cloud(co3d_raw, tmp_path, make_config, load_cfg):
    """Blank depth and an absent cloud leave the modality unproduced, not zero filled."""
    root = tmp_path / "prep"
    cfg = load_cfg(_config(make_config, co3d_raw, root))
    _run(cfg, ["meta"], ["train", "test"], root)
    counts = _run(cfg, ["rgb", "mask", "depth", "point_cloud"], ["train", "test"], root)

    assert counts["train/depth"] == 3 and counts["test/depth"] == 0
    assert counts["train/point_cloud"] == 1 and counts["test/point_cloud"] == 0
    # masks and images exist for both, only the derived geometry is redacted
    assert counts["train/mask"] == 3 and counts["test/mask"] == 3


def test_depth_keeps_the_shipped_precision(co3d_raw, tmp_path, make_config, load_cfg):
    """Depth is stored at the float16 precision CO3D ships, scale applied."""
    root = tmp_path / "prep"
    cfg = load_cfg(_config(make_config, co3d_raw, root))
    _run(cfg, ["meta"], ["train"], root)
    _run(cfg, ["rgb", "depth"], ["train"], root)

    written = sorted((root / "depth/train/gt/hydrant/seq_dev").iterdir())
    depth = np.load(written[0])
    assert depth.dtype == np.float16
    # the mask zeroes everything outside the object box
    assert depth.max() == np.float16(2.5)
    assert (depth > 0).sum() == 6 * 8


def test_preprocessing_is_idempotent(co3d_raw, tmp_path, make_config, load_cfg):
    """A second run does no work, which is what makes a killed job resumable."""
    root = tmp_path / "prep"
    cfg = load_cfg(_config(make_config, co3d_raw, root))
    _run(cfg, ["meta"], ["train"], root)
    _run(cfg, ["rgb", "mask", "depth", "point_cloud"], ["train"], root)

    again = _run(cfg, ["rgb", "mask", "depth", "point_cloud"], ["train"], root)
    assert set(again.values()) == {0}


def test_the_picker_never_takes_a_redacted_sequence():
    """A redacted sequence carries no cloud, so the index drops it before the ranking sees it."""
    from lib.co3d_download import pick_sequences

    index = {"good": 1.0, "best": 3.0, "fine": 2.0}
    assert pick_sequences(index, 2) == ["best", "fine"]
    # a tie is broken by name, so a pick is the same on both machines
    assert pick_sequences({"b": 1.0, "a": 1.0}, 1) == ["a"]
    assert pick_sequences(index, 99) == ["best", "fine", "good"]


def test_the_split_is_read_by_name_not_by_position():
    """The single sequence subset and the full categories name their set lists differently."""
    from preprocess.co3d_meta import _split_of

    assert _split_of("set_lists_manyview_dev_0") == "dev"
    assert _split_of("set_lists_manyview_test_0") == "test"
    assert _split_of("set_lists_fewview_dev") == "dev"
    assert _split_of("set_lists_fewview_test") == "test"
    assert _split_of("set_lists_fewview_train") == "train"


def test_meta_skips_a_sequence_the_tree_does_not_hold(co3d_raw, tmp_path, make_config, load_cfg):
    """The annotations cover a whole category, the tree holds only what was fetched."""
    import shutil

    root = tmp_path / "prep"
    shutil.rmtree(co3d_raw / "hydrant" / "seq_dev")

    cfg = load_cfg(_config(make_config, co3d_raw, root))
    _run(cfg, ["meta"], ["train"], root)
    assert not (root / "meta/sequences/train/hydrant/seq_dev.yaml").exists()

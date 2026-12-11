r"""
Ground truth visibility of one sequence with a scanned object, and how well its labelings match.

Places every frame's SAM3D cells on the scanned object's cloud by the shape alignment alone, flags
the frames whose best placement does not clearly beat another rotation, labels each placed cell
seen or not seen from the scanned mesh and the frame's true camera and mask, and leaves the cells
off the surface without a true label. Tokens follow the labeling's token rule. Each labeling run
of the sequence is scored per cell and per token, and its pose compared with the placement.
Writes the true labels and the record, with the sequence's table, under eval.

    sam3dv infer -c tasks/visibility_truth --set dataset.root_dir=data/dtc_prep \
        --set dataset.raw_dir=data/dtc --set dataset.categories=null --set inference.subset=test \
        --set 'tasks.visibility_truth.run="<run>"' --set 'tasks.visibility_truth.sequence="<seq>"' \
        --set 'tasks.visibility_truth.labels.fitted="<run>"' \
        --set 'tasks.visibility_truth.labels.sam3d_pose="<run>"'
"""

import json
import multiprocessing
from datetime import UTC, datetime

import numpy as np
import yaml
from scipy.spatial import cKDTree

from core import meta as meta_io
from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError, DataError
from core.layout import Layout
from lib import dtc
from lib import shape_score as score
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.co3d import project
from lib.loaders import load_gray, load_points
from lib.record import record_path
from tasks.visibility_labeling import VisibilityLabelingTask

# the labeling task whose runs are scored
LABELING = "visibility_labeling"
# shared state of workers
_JOB = {}
# mask value of half probability
MASK_HALF = 127
# confusion counts of seen against not seen, and the unknown predictions apart
COUNTS = ("tp", "fp", "fn", "tn", "unknown_seen", "unknown_not_seen")
# scores of seen from the counts
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
# frame sets a labeling is scored on
FRAME_SETS = ("all", "kept", "ambiguous")
# the scored units
UNITS = ("cells", "tokens")
# the pose errors per frame
POSE = ("rotation_deg", "shift_cells", "scale_ratio")
# the printed columns of the sequence's table
PRINTED = ("source", "frames", "count", "unit", "unknown", *METRICS, *POSE, "off_surface")


def place_shape(unit, shape_truth, distinct_degrees):
    """Similarity of the unit cells onto the cloud, and how clearly the best start wins."""
    starts = score.coarse_starts(unit, shape_truth)
    scale, turn, shift = score.fit_shape(unit, shape_truth, starts)
    distances = np.array([d for _, d in starts])
    best = int(np.nanargmin(distances))
    # starts landing on another rotation
    winner = starts[best][0][1]
    other = [d for found, d in starts if vis.angle(winner.T @ found[1]) > distinct_degrees]
    second = float(np.nanmin(other)) if other else float("inf")
    return {
        "scale": float(scale),
        "turn": turn,
        "shift": shift,
        "best": float(distances[best]),
        "second": second,
        "ratio": second / float(distances[best]),
    }


# unit points into the world
def to_world(unit, placement):
    return placement["scale"] * unit @ placement["turn"] + placement["shift"]


def visible(scene, points, frame, mask):
    """Points the camera sees, first mesh hit and inside the true mask."""
    pixels, _ = project(frame["camera"], frame["size"], points)
    height, width = frame["size"]
    cols = np.clip(np.round(pixels[:, 0]).astype(np.int64), 0, width - 1)
    rows = np.clip(np.round(pixels[:, 1]).astype(np.int64), 0, height - 1)
    return (dtc.seen_counts(scene, points, [frame]) > 0) & (mask[rows, cols] > MASK_HALF)


def true_cells(placement, unit, cloud, tree, scene, frame, mask, surface_cells):
    """True class per cell and its distance to the scanned surface, in cells."""
    cell = placement["scale"] / voxel_lib.GRID
    distance, nearest = tree.query(to_world(unit, placement))
    distance = distance / cell
    on = distance <= surface_cells
    seen = visible(scene, cloud[nearest], frame, mask)
    labels = np.where(on, np.where(seen, vis.SEEN, vis.NOT_SEEN), vis.UNKNOWN)
    return labels.astype(np.int8), distance


def confusion(predicted, true):
    """Counts of predicted seen against truly seen, over the elements with a true label."""
    truly_seen, truly_hidden = true == vis.SEEN, true == vis.NOT_SEEN
    said_seen, said_hidden = predicted == vis.SEEN, predicted == vis.NOT_SEEN
    said_unknown = predicted == vis.UNKNOWN
    pairs = (
        (said_seen, truly_seen),
        (said_seen, truly_hidden),
        (said_hidden, truly_seen),
        (said_hidden, truly_hidden),
        (said_unknown, truly_seen),
        (said_unknown, truly_hidden),
    )
    return {name: int((a & b).sum()) for name, (a, b) in zip(COUNTS, pairs)}


# ratio, nan when empty
def _ratio(top, bottom):
    return top / bottom if bottom else float("nan")


def metrics(counts):
    """Accuracy, balanced accuracy, precision, recall and F1 of seen from the counts."""
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    recall, specificity = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    precision = _ratio(tp, tp + fp)
    return {
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


# counts summed over frames
def pool(rows):
    return {name: int(sum(row[name] for row in rows)) for name in COUNTS}


def frame_set(frames, source, name):
    """Record rows of one set: all or kept unambiguous frames, or the ambiguous ones."""
    if name == "all":
        return [f for f in frames if not f["ambiguous"]]
    if name == "kept":
        return [f for f in frames if not f["ambiguous"] and f[source]["kept"]]
    return [f for f in frames if f["ambiguous"]]


def world_pose(pose, frame):
    """Scale, rotation and shift of a camera pose, p_cam = (unit * s) @ M + t, in the world."""
    M, t, s = pose
    R = np.asarray(frame.camera["R"], np.float64)
    return s * frame.scale, M @ R.T, frame.to_world(np.asarray(t, np.float64)[None])[0]


def camera_pose(placement, frame):
    """The placement as a camera pose, p_cam = (unit * s) @ M + t."""
    R = np.asarray(frame.camera["R"], np.float64)
    t = frame.from_world(placement["shift"][None])[0]
    return placement["turn"] @ R, t, placement["scale"] / frame.scale


def pose_error(pose, frame, placement):
    """Rotation in degrees, shift in cells and scale ratio of a pose against the placement."""
    scale, turn, shift = world_pose(pose, frame)
    cell = placement["scale"] / voxel_lib.GRID
    return {
        "rotation_deg": vis.angle(turn.T @ placement["turn"]),
        "shift_cells": float(np.linalg.norm(shift - placement["shift"]) / cell),
        "scale_ratio": float(scale / placement["scale"]),
    }


def table(frames, sources, head=None):
    """Rows per source, frame set and unit: pooled counts, scores, median pose errors."""
    ambiguous = sum(f["ambiguous"] for f in frames)
    rows = []
    for source in sources:
        for name in FRAME_SETS:
            chosen = frame_set(frames, source, name)
            if not chosen:
                continue
            cells = sum(f["cells"] for f in chosen)
            off = sum(f["cells_off_surface"] for f in chosen) / cells
            pose = {k: float(np.median([f[source]["pose"][k] for f in chosen])) for k in POSE}
            for unit in UNITS:
                counts = pool([f[source][unit] for f in chosen])
                labeled = sum(counts.values())
                rows.append(
                    {
                        **(head or {}),
                        "source": source,
                        "frames": name,
                        "count": len(chosen),
                        "unit": unit,
                        **counts,
                        "unknown": (counts["unknown_seen"] + counts["unknown_not_seen"]) / labeled,
                        **metrics(counts),
                        **pose,
                        "off_surface": off,
                        "ambiguous": ambiguous,
                    }
                )
    return rows


# one printed table cell
def _cell(value):
    return f"{value:>10.4g}" if isinstance(value, float) else f"{value!s:>10s}"


# unit cells of one frame
def _unit(cells):
    return (cells + 0.5) / voxel_lib.GRID - 0.5


# place one frame's cells
def _place(name):
    cells = voxel_lib.load(_JOB["folder"] / name, "processed")
    return name, place_shape(_unit(cells), _JOB["truth"], _JOB["distinct_degrees"])


# counts and scores of one label set
def _scored(predicted, true):
    counts = confusion(predicted, true)
    return {**counts, **metrics(counts)}


@TASKS.register("visibility_truth")
class VisibilityTruthTask(BaseTask):
    """Scores the visibility labels of one DTC sequence against the scanned object."""

    # One labeling run, checked against the per frame run
    @staticmethod
    def _get_labeling(layout, subset, run, source, source_run, sequence):
        path = record_path(layout, subset, run)
        payload = json.loads(path.read_text())
        if payload["task"] != LABELING or payload["ray_cast"] != source:
            raise ConfigError(f"run {run!r} is no {source} labeling")
        if payload["source_run"] != source_run or payload["sequence"] != sequence:
            raise ConfigError(f"run {run!r} labels another run or sequence")
        config = yaml.safe_load(path.with_name(f"{path.stem}.config.yaml").read_text())
        return {
            "folder": path.parent / run / sequence,
            "kept": {f["frame"]: f["kept"] for f in payload["frames"]},
            "border": config["tasks"][LABELING]["border_pixels"],
        }

    # Scanned object: its cloud and the placed mesh
    def _scan(self, meta, raw_dir):
        cloud = load_points(self.layout.resolve(meta_io.rpath(meta, "point_cloud")))
        pose = np.asarray(meta["T_world_object"], np.float64)
        return cloud, dtc.mesh_world(dtc.model_path(raw_dir, meta["model"]), pose)

    # Place every frame on the scanned cloud
    def _placements(self, names, shape_truth, folder, options):
        _JOB.update(folder=folder, truth=shape_truth, distinct_degrees=options["distinct_degrees"])
        with multiprocessing.get_context("fork").Pool(options["workers"]) as pool:
            return dict(pool.imap(_place, names))

    # One labeling of one frame against the truth
    def _score_labeling(self, labeling, name, cells, labels, token_labels, frame, placement):
        found = np.load(labeling["folder"] / name / "visibility.npz")
        if not np.array_equal(found["cells"], cells):
            raise DataError(f"labeling cells of {name} differ from the per frame run")
        pose = (found["rotation"], found["translation"], float(found["scale"]))
        return {
            "kept": bool(labeling["kept"][name]),
            "cells": _scored(found["cell_labels"], labels),
            "tokens": _scored(found["token_labels"], token_labels),
            "pose": pose_error(pose, frame, placement),
        }

    # True labels and scores of one frame
    def _truth_frame(self, record, placement, scan, out_dir):
        name = record["frame"]
        cells = voxel_lib.load(self.folder / name, "processed")
        meta = self.meta[name]
        mask = load_gray(self.layout.resolve(meta_io.rpath(meta, "mask", self.variants["mask"])))
        cloud, tree, scene = scan
        labels, distance = true_cells(
            placement, _unit(cells), cloud, tree, scene, meta, mask, self.surface_cells
        )
        tokens, token_labels = vis.label_tokens(cells, labels)
        frame = self.labeler._load_pointmap(record)
        rotation, translation, scale = camera_pose(placement, frame)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "visibility.npz",
            cells=cells,
            cell_labels=labels,
            tokens=tokens,
            token_labels=token_labels,
            rotation=rotation,
            translation=translation,
            scale=scale,
        )
        row = {
            "frame": name,
            "ambiguous": bool(placement["ratio"] < self.ambiguity_ratio),
            "align_ratio": placement["ratio"],
            "align_distance_cells": placement["best"] / (placement["scale"] / voxel_lib.GRID),
            "align_scale": placement["scale"],
            "cells": len(cells),
            "cells_off_surface": int((labels == vis.UNKNOWN).sum()),
            "cells_seen": int((labels == vis.SEEN).sum()),
            "cells_not_seen": int((labels == vis.NOT_SEEN).sum()),
            "surface_distance_median_cells": float(np.median(distance)),
            "tokens": len(tokens),
            "tokens_no_truth": int((token_labels == vis.UNKNOWN).sum()),
        }
        for source, labeling in self.labelings.items():
            row[source] = self._score_labeling(
                labeling, name, cells, labels, token_labels, frame, placement
            )
        return row

    # Print one frame's numbers
    def _print_frame(self, row):
        scores = "  ".join(
            f"{source} cells F1 {row[source]['cells']['f1']:.3f} "
            f"rot {row[source]['pose']['rotation_deg']:5.1f} deg"
            for source in self.labelings
        )
        flag = " ambiguous" if row["ambiguous"] else ""
        print(
            f"{row['frame']}  ratio {row['align_ratio']:.2f}{flag}  off surface "
            f"{row['cells_off_surface'] / row['cells']:.1%}  {scores}"
        )

    # Print the sequence's table
    @staticmethod
    def _print_table(rows):
        print("  ".join(f"{c:>10s}" for c in PRINTED))
        for row in rows:
            print("  ".join(_cell(row[c]) for c in PRINTED))

    # Main run
    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options.get("sequence"))
        run = options.get("run")
        dataset = section(cfg, "dataset")
        self.variants = {"mask": dataset.get("mask_type"), "depth": dataset.get("depth_type")}
        self.layout = Layout.from_config(cfg)
        self.surface_cells = float(options["surface_cells"])
        self.ambiguity_ratio = float(options["ambiguity_ratio"])

        # Get the recorded frames, their meta and the labelings
        records, self.folder = VisibilityLabelingTask._get_records(
            self.layout, subset, run, sequence
        )
        category, self.meta = VisibilityLabelingTask._get_frames_meta(self.layout, subset, sequence)
        meta = meta_io.load_meta(
            self.layout.sequence_meta_file(subset, category, sequence, processed=True)
        )
        if "T_world_object" not in meta:
            raise ConfigError(f"sequence {sequence!r} has no scanned object, DTC only")
        self.labelings = {
            source: self._get_labeling(self.layout, subset, labeling, source, run, sequence)
            for source, labeling in dict(options["labels"]).items()
        }
        labeled = set.intersection(*(set(lab["kept"]) for lab in self.labelings.values()))
        records = [r for r in records if r["frame"] in labeled]

        # Pointmap frames read like the labeling
        self.labeler = VisibilityLabelingTask()
        self.labeler.variants, self.labeler.layout = self.variants, self.layout
        self.labeler.folder, self.labeler.meta = self.folder, self.meta
        self.labeler.border = next(iter(self.labelings.values()))["border"]

        # Place every frame, then build the ray casting scene
        cloud, mesh = self._scan(meta, dataset.get("raw_dir"))
        names = [r["frame"] for r in records]
        placements = self._placements(names, score.Truth(cloud), self.folder, options)
        scan = (cloud, cKDTree(cloud), dtc.raycast_scene(*mesh))

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_root = self.output_dir(cfg) / run_id / sequence

        # Label and score every frame
        rows = []
        for record in records:
            row = self._truth_frame(
                record, placements[record["frame"]], scan, out_root / record["frame"]
            )
            self._print_frame(row)
            rows.append(row)
        summary = table(rows, self.labelings)
        self._print_table(summary)

        payload = {
            "sequence": sequence,
            "category": category,
            "source_run": run,
            "labels": dict(options["labels"]),
            "surface_cells": self.surface_cells,
            "distinct_degrees": float(options["distinct_degrees"]),
            "ambiguity_ratio": self.ambiguity_ratio,
            "table": summary,
            "frames": rows,
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        ambiguous = sum(r["ambiguous"] for r in rows)
        return f"run {run_id}, {len(rows)} frames, {ambiguous} ambiguous"

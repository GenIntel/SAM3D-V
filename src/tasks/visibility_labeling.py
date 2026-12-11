"""
Visibility labels of one recorded sequence.

Fits every frame's SAM3D cells onto its pointmap, by DINOv2 feature matching against SAM3D's mesh
and an ICP kept when it raises the soft VSD, labels the cells and tokens as seen, not seen or
unknown, flags the frames that fail the sequence's VSD gate, and writes the labels and the record
under eval, a figure per frame under outputs.

    sam3dv infer -c tasks/visibility_labeling
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from core import meta as meta_io
from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import mesh as mesh_lib
from lib import pointmap as pointmap_lib
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.loaders import load_gray, load_image
from lib.pose import frames_of, to_matrix
from lib.record import record_path
from lib.render import Renderer, fit_distance

_NAMES = ("unknown", "seen", "not seen")
# render axes with the camera's y up, the renderer reads up from the last row
_CAMERA_BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
# band orange, pointmap grey, cells blue
_BAND, _POINTMAP, _CELLS = [1.0, 0.55, 0.0], [0.35, 0.35, 0.35], [0.12, 0.47, 0.71]
# percentile of the masked points' distance to their centre that frames the object
_FRAME_PERCENTILE = 95


@TASKS.register("visibility_labeling")
class VisibilityLabelingTask(BaseTask):
    """Labels SAM3D's cells and tokens on every frame of one recorded sequence."""

    # Get the recorded frames and their files
    @staticmethod
    def _get_records(layout, subset, run, sequence):
        path = record_path(layout, subset, run)
        with open(path) as handle:
            payload = json.load(handle)
        frames = frames_of(payload, sequence=sequence)
        if not frames:
            raise ConfigError(f"run {run!r} holds no sequence {sequence!r}")
        method = payload["results"][0]["method"]
        folder = path.parent / run / method / sequence
        if not (folder / frames[0]["frame"] / "pointmap.npy").is_file():
            raise ConfigError(f"run {run!r} saved no pointmaps, looked in {folder}")
        return frames, folder

    # Get the category and every frame's meta data
    @staticmethod
    def _get_frames_meta(layout, subset, sequence):
        found = list(layout.sequences_dir(subset, processed=True).glob(f"*/{sequence}.yaml"))
        if not found:
            raise ConfigError(f"no processed sequence meta for {sequence!r} under {subset}")
        with open(found[0]) as handle:
            frames = yaml.safe_load(handle)["frames"]
        return found[0].parent.name, {f["name"]: f for f in frames}

    # Load one frame's mask and dataset depth, none where the dataset has no depth
    def _mask_and_depth(self, name):
        meta = self.meta[name]
        mask = load_gray(self.layout.resolve(meta_io.rpath(meta, "mask", self.variants["mask"])))
        path = meta_io.rpath(meta, "depth", self.variants["depth"])
        depth = None if path is None else np.load(self.layout.resolve(path))
        return meta, mask, depth

    # Load one frame's reference surface
    def _load_pointmap(self, record):
        name = record["frame"]
        meta, mask, depth = self._mask_and_depth(name)
        if self.reference == "gt_depth":
            return vis.Frame.from_depth(
                depth, mask, meta["camera"], meta["size"], self.border, self.stride
            )
        pointmap = pointmap_lib.load(self.folder / name)["xyz"]
        return vis.Frame(pointmap, mask, depth, meta["camera"], record["intrinsics"], self.border)

    # Dataset units per unit of SAM3D's pose, one when the reference is the pointmap itself
    def _pose_units(self, record):
        if self.reference != "gt_depth":
            return 1.0
        name = record["frame"]
        meta, mask, depth = self._mask_and_depth(name)
        moge = vis.Frame(
            pointmap_lib.load(self.folder / name)["xyz"],
            mask,
            depth,
            meta["camera"],
            record["intrinsics"],
            self.border,
        )
        return moge.scale

    # SAM3D's pose of one frame, its own rotation before any flip fix
    @staticmethod
    def _get_sam3d_pose(record, units=1.0):
        rotation = to_matrix(record.get("sam3d_rotation", record["rotation"]))[0]
        translation = np.asarray(record["translation"], np.float64).reshape(3) * units
        scale = float(np.mean(record["scale"])) * units
        return rotation, translation, scale

    # Build the noise model over every few frames
    def _noise_model(self, records, options):
        noise = options["noise"]
        if noise.get("kind", "pooled") == "fixed":
            model = vis.FixedNoise(noise["sigma_cells"], noise["bin_cells"], noise["range_cells"])
            print(
                f"fixed noise, sigma {float(noise['sigma_cells']):.2f} cells, "
                f"P(same surface) falls below a half at {model.half_distance():.2f} cells"
            )
            return model
        used = records[:: noise["frame_stride"]]
        frames = [self._load_pointmap(r) for r in used]
        keep = [i for i, f in enumerate(frames) if np.isfinite(f.scale)]
        frames = [frames[i] for i in keep]
        cell_sizes = [
            self._get_sam3d_pose(used[i], self._pose_units(used[i]))[2] / voxel_lib.GRID
            for i in keep
        ]
        pooled = vis.pool_distances(
            frames, cell_sizes, noise["points_per_frame"], noise["bin_cells"], noise["range_cells"]
        )
        model = vis.NoiseModel(pooled, noise["bin_cells"], noise["range_cells"])
        print(
            f"noise model over {len(frames)} frames, {len(pooled)} distances, "
            f"P(same surface) falls below a half at {model.half_distance():.2f} cells"
        )
        return model

    # VSD of one pose
    @staticmethod
    def _score(frame, occupancy, pose, noise):
        first, hits = vis.raycast(frame, occupancy, pose)
        vsd, parts, _, _ = vis.soft_vsd(frame, first, hits, noise, pose[2] / voxel_lib.GRID)
        return vsd, parts, first

    # Fit the cells onto the frame
    def _fit(self, frame, unit, occupancy, noise, name, fit):
        if not (self.folder / name / mesh_lib.FILE).is_file():
            raise ConfigError(f"run saved no mesh, looked in {self.folder / name}")
        rgb = np.asarray(load_image(self.layout.resolve(meta_io.rpath(self.meta[name], "rgb"))))
        views = [(a, e) for e in fit["elevations"] for a in range(0, 360, fit["azimuth_step"])]
        # seed per frame
        rng = np.random.default_rng([fit["seed"], *name.encode()])
        feature, matches, inliers = vis.match_pose(
            vis.load_model(fit["model"]),
            rgb[..., :3] / 255,
            frame,
            mesh_lib.load(self.folder / name),
            views,
            fit["confidence"],
            fit["max_draws"],
            rng,
        )
        thinned = vis.thin(frame.seen, fit["thin_cells"] * feature[2] / voxel_lib.GRID)
        refined, steps = vis.fit(unit, feature, thinned, fit["iterations"], fit["tolerance"])
        # keep the higher VSD
        poses = {"feature": feature, "feature_icp": refined}
        scores = {kept: self._score(frame, occupancy, pose, noise) for kept, pose in poses.items()}
        kept = max(scores, key=lambda k: scores[k][0])
        numbers = {
            "fit_kept": kept,
            "fit_matches": matches,
            "fit_inliers": inliers,
            "fit_iterations": steps,
        }
        return poses[kept], scores[kept], numbers

    # Label one frame's cells and tokens and score its fit
    def _label_frame(self, frame, cells, start, noise, options, name):
        unit = (cells + 0.5) / voxel_lib.GRID - 0.5
        occupancy = np.zeros((voxel_lib.GRID,) * 3, bool)
        occupancy[tuple(cells.T)] = True
        # the same score at SAM3D's own pose
        before = self._score(frame, occupancy, start, noise)
        # pose the rays are cast from
        ray_cast = options["ray_cast"]
        if ray_cast == "fitted":
            pose, score, fitted = self._fit(frame, unit, occupancy, noise, name, options["fit"])
        elif ray_cast == "sam3d_pose":
            pose, score = start, before
            fitted = {"fit_kept": ray_cast, "fit_matches": 0, "fit_inliers": 0, "fit_iterations": 0}
        else:
            raise ConfigError(f"ray_cast {ray_cast!r} is neither 'fitted' nor 'sam3d_pose'")
        after, parts, first = score
        cell_labels = vis.label_cells(frame, cells, first)
        tokens, token_labels = vis.label_tokens(cells, cell_labels)
        numbers = {
            "fit_rotation_deg": vis.angle(start[0].T @ pose[0]),
            "fit_scale": pose[2] / start[2],
            "fit_shift_cells": float(
                np.linalg.norm(pose[1] - start[1]) / (start[2] / voxel_lib.GRID)
            ),
            **fitted,
            "vsd_before": before[0],
            "vsd": after,
            **{f"vsd_{k.replace(' ', '_')}": float(v) for k, v in parts.items()},
            **{
                f"cells_{n.replace(' ', '_')}": int((cell_labels == i).sum())
                for i, n in enumerate(_NAMES)
            },
            **{
                f"tokens_{n.replace(' ', '_')}": int((token_labels == i).sum())
                for i, n in enumerate(_NAMES)
            },
        }
        labels = {
            "cells": cells,
            "cell_labels": cell_labels,
            "tokens": tokens,
            "token_labels": token_labels,
            "rotation": pose[0],
            "translation": pose[1],
            "scale": pose[2],
        }
        drawing = {"unit": unit, "start": start, "pose": pose, "first": first}
        return numbers, labels, drawing

    # View and framing of the camera's own position, looking at the object
    def _camera_view(self, centre, radius):
        distance = float(np.linalg.norm(centre))
        fov = 2 * np.degrees(np.arctan(self.room * radius / distance))
        return {"camera": (-centre / distance)[[0, 2, 1]]}, distance, fov

    # Points seen from the camera's own position
    def _from_camera(self, points, colors, centre, radius):
        view, distance, fov = self._camera_view(centre, radius)
        shot = self.render.points(points, colors, view, centre, distance, _CAMERA_BASIS, fov=fov)
        return next(iter(shot.values()))

    # Cubes seen from the camera's own position, their corners placed by the pose
    def _cubes_from_camera(self, cubes, pose, centre, radius):
        corners, faces, colors = cubes
        placed = vis.place(corners / voxel_lib.GRID - 0.5, pose)
        view, distance, fov = self._camera_view(centre, radius)
        shot = self.render.images(
            placed, faces, colors, view, centre, distance, _CAMERA_BASIS, fov=fov
        )
        return next(iter(shot.values()))

    # Draw one frame's figure
    def _figure(self, path, name, frame, numbers, labels, drawing):
        fig, axes = plt.subplots(3, 4, figsize=(24, 17))
        rgb = load_image(self.layout.resolve(meta_io.rpath(self.meta[name], "rgb")))
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title("frame, the viewing angle", fontsize=9)
        colors = pointmap_lib.load(self.folder / name)["colors"]
        # photo colours onto the reference surface's own grid
        if colors.shape[:2] != frame.grid:
            colors = vis.sample(colors, frame.grid)
        finite = np.isfinite(frame.xyz).all(axis=2)
        centre = frame.seen.mean(axis=0)
        radius = float(
            np.percentile(np.linalg.norm(frame.seen - centre, axis=1), _FRAME_PERCENTILE)
        )
        axes[0, 1].imshow(self._from_camera(frame.xyz[finite], colors[finite], centre, radius))
        axes[0, 1].set_title("MoGe pointmap, from the camera", fontsize=9)
        masked = np.concatenate([colors[frame.core], np.tile(_BAND, (frame.band.sum(), 1))])
        points = np.concatenate([frame.seen, np.nan_to_num(frame.xyz[frame.band])])
        axes[0, 2].imshow(self._from_camera(points, masked, centre, radius))
        axes[0, 2].set_title("masked pointmap, the band in orange is unknown", fontsize=9)
        axes[0, 3].imshow(vis.labels_on_frame(rgb, frame, labels, drawing["first"]))
        axes[0, 3].set_title(
            "labels on the frame, the cell each pixel meets first at the fitted pose,\n"
            "seen green, not seen red, unknown grey",
            fontsize=9,
        )
        own = colors[frame.core]
        for ax, pose, tint_points, title in (
            (axes[1, 0], drawing["start"], None, "before the fit, SAM3D's pose"),
            (axes[1, 1], drawing["pose"], None, "after the fit"),
            (axes[1, 2], drawing["start"], own, "before the fit, pointmap in its colours"),
            (axes[1, 3], drawing["pose"], own, "after the fit, pointmap in its colours"),
        ):
            placed = vis.place(drawing["unit"], pose)
            if tint_points is None:
                tint_points = np.tile(_POINTMAP, (len(frame.seen), 1))
            both = np.concatenate([frame.seen, placed])
            tint = np.concatenate([tint_points, np.tile(_CELLS, (len(placed), 1))])
            ax.imshow(self._from_camera(both, tint, centre, radius))
            ax.set_title(f"{title}, from the camera, SAM3D cells blue", fontsize=9)
        # the cells as cubes from the viewers' viewpoints
        cubes = voxel_lib.shaded_cubes(labels["cells"], vis.CLASS_COLORS[labels["cell_labels"]])
        middle = np.full(3, voxel_lib.GRID / 2.0)
        shots = self.render.images(*cubes, self.views, middle, self.distance)
        for ax, (view, image) in zip(axes[2], shots.items()):
            ax.imshow(image)
            ax.set_title(f"cells {view}, seen green, not seen red, unknown grey", fontsize=9)
        axes[2, 3].imshow(self._cubes_from_camera(cubes, drawing["pose"], centre, radius))
        axes[2, 3].set_title(
            "cells from the camera at the fitted pose, seen green, not seen red, unknown grey",
            fontsize=9,
        )
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"{name} | fit {numbers['fit_rotation_deg']:.1f} deg, "
            f"scale x{numbers['fit_scale']:.3f}, shift {numbers['fit_shift_cells']:.1f} cells | "
            f"VSD {numbers['vsd_before']:.3f} -> "
            f"{numbers['vsd']:.3f} | tokens seen {numbers['tokens_seen']}, not seen "
            f"{numbers['tokens_not_seen']}, unknown {numbers['tokens_unknown']} | cells seen "
            f"{numbers['cells_seen']}, not seen {numbers['cells_not_seen']}, unknown "
            f"{numbers['cells_unknown']}"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(path, dpi=90)
        plt.close(fig)

    # Print one frame's numbers
    @staticmethod
    def _print_frame(name, numbers):
        print(
            f"{name}  fit {numbers['fit_kept']} {numbers['fit_rotation_deg']:5.1f} deg  "
            f"x{numbers['fit_scale']:.3f}  "
            f"VSD {numbers['vsd_before']:.3f} -> {numbers['vsd']:.3f}  "
            f"tokens seen/not seen/unknown {numbers['tokens_seen']}/{numbers['tokens_not_seen']}/"
            f"{numbers['tokens_unknown']}"
        )

    # Print the gate and the dropped frames
    @staticmethod
    def _print_sequence(rows, threshold):
        dropped = [r for r in rows if not r["kept"]]
        scores = np.array([r["vsd"] for r in rows])
        print(
            f"\n{len(rows)} frames, VSD median {np.median(scores):.3f}, gate {threshold:.3f}, "
            f"{len(rows) - len(dropped)} kept, {len(dropped)} dropped"
        )
        for r in sorted(dropped, key=lambda r: r["vsd"]):
            print(f"  dropped {r['frame']}  VSD {r['vsd']:.3f}")

    # Main run
    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options.get("sequence"))
        run = options.get("run")
        dataset = section(cfg, "dataset")
        self.variants = {"mask": dataset.get("mask_type"), "depth": dataset.get("depth_type")}
        self.border = options["border_pixels"]
        self.layout = Layout.from_config(cfg)
        self.views = dict(options["views"])
        self.reference = str(options.get("reference", "moge"))
        if self.reference not in ("moge", "gt_depth"):
            raise ConfigError(f"reference {self.reference!r} is neither 'moge' nor 'gt_depth'")
        self.stride = int(options.get("reference_stride", 1))
        self.room = float(options["room"])
        self.distance = fit_distance(self.room, voxel_lib.GRID)
        self.render = Renderer()

        # Get the recorded frames and their meta
        records, self.folder = self._get_records(self.layout, subset, run, sequence)
        category, self.meta = self._get_frames_meta(self.layout, subset, sequence)

        # Build the noise model once for the sequence
        noise = self._noise_model(records, options)

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_root = self.output_dir(cfg) / run_id / sequence
        figure_root = Path(options["out_dir"]) / run_id / category / sequence
        if options.get("figures"):
            figure_root.mkdir(parents=True, exist_ok=True)

        # Label every frame
        rows = []
        for record in records:
            name = record["frame"]
            frame = self._load_pointmap(record)
            if not np.isfinite(frame.scale):
                print(f"{name}  no CO3D depth for the scale, skipped")
                continue
            cells = voxel_lib.load(self.folder / name, "processed")
            numbers, labels, drawing = self._label_frame(
                frame,
                cells,
                self._get_sam3d_pose(record, self._pose_units(record)),
                noise,
                options,
                name,
            )
            out_dir = out_root / name
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / "visibility.npz", **labels)
            if options.get("figures"):
                self._figure(figure_root / f"{name}.png", name, frame, numbers, labels, drawing)
            self._print_frame(name, numbers)
            rows.append({"frame": name, **numbers})

        # Gate the frames on the sequence's own VSD
        threshold = vis.gate([r["vsd"] for r in rows])
        for r in rows:
            r["kept"] = bool(r["vsd"] >= threshold)
        self._print_sequence(rows, threshold)

        payload = {
            "sequence": sequence,
            "source_run": run,
            "ray_cast": options["ray_cast"],
            "reference": self.reference,
            "reference_stride": self.stride,
            "gate": threshold,
            "noise_half_distance_cells": noise.half_distance(),
            "frames": rows,
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        kept = sum(r["kept"] for r in rows)
        return f"run {run_id}, {kept} of {len(rows)} frames kept, gate VSD {threshold:.3f}"

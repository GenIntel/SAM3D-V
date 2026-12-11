"""
Sculpting over one sequence.

The first frames, the burn-in, run as SAM3D per frame; the one whose cells the others agree with
most is the anchor, the only burn-in frame the records keep, and its shape starts the next frame.
From then on every frame starts from the previous output, its certain tokens held by RePaint, and
in stage 2 the certain cells held on the previous frame's features. With a guidance strength, every
stage 1 step also pulls the chosen pose groups toward the carried frame's pose latent.
Each frame is gated against the last accepted frame; an accepted frame updates the evidence record
with the cells the visibility probe sees and the empty cells of the units it sees, a rejected one
does not. The offline options, cast labels, a cast carving or the VSD gate, label every frame
against the noise model of the recorded per frame run instead, the cast made from the pose fitted
onto the pointmap or from SAM3D's own pose. The object is the sculpt filled,
unit by unit, by the last accepted frame that saw the unit, without the cells the record calls
empty; its mesh is the last accepted frame's mesh cut to the object.

    Lugmayr et al. 2022, RePaint, arXiv:2201.09865, https://arxiv.org/abs/2201.09865
    Meng et al. 2022, SDEdit, arXiv:2108.01073, https://arxiv.org/abs/2108.01073
    Aytekin et al. 2026, Grasp in Gaussians, arXiv:2604.12929, https://arxiv.org/abs/2604.12929

    sam3dv infer -c tasks/sculpting
"""

import numpy as np
import torch

from core.base_task import TASKS
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import mesh as mesh_lib
from lib import sculpting
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.evidence import Evidence
from tasks.per_frame_reconstruction import _array
from tasks.visibility_labeling import VisibilityLabelingTask
from tasks.visibility_online import VisibilityHead
from tasks.visibility_probe import SIDES
from tasks.warm_start import WarmStartTask

# poses a ray cast is made from, the labeling's ray_cast values
CASTS = ("fitted", "sam3d_pose")


@TASKS.register("sculpting")
class SculptingTask(WarmStartTask):
    """One sculpted object over a sequence, every frame built around its held tokens."""

    # masks, and for the offline options the labeling on the recorded run's noise model
    def _labeler(self, cfg, subset, sequence):
        labeler = VisibilityLabelingTask()
        dataset = section(cfg, "dataset")
        labeler.variants = {"mask": dataset.get("mask_type"), "depth": dataset.get("depth_type")}
        labeler.border = self.seen["border_pixels"]
        labeler.reference = str(self.seen["reference"])
        labeler.stride = int(self.seen["reference_stride"])
        labeler.layout = Layout.from_config(cfg)
        _, labeler.meta = labeler._get_frames_meta(labeler.layout, subset, sequence)
        self.noise = None
        if self.offline:
            records, labeler.folder = labeler._get_records(
                labeler.layout, subset, self.raw_run, sequence
            )
            self.noise = labeler._noise_model(records, self.seen)
        return labeler

    # Attach the probe before sampling
    def _on_sample(self, method, sample):
        if self.seen["source"] != "probe":
            return
        self.method = method
        if self.head is None:
            probe = self.seen["probe"]
            kinds = {stage: probe["kind"] for stage in SIDES}
            self.head = VisibilityHead(
                method.load(), probe["heads"], kinds, method.run_args["seed"]
            )
        self.head.attach()

    # Keep the frame's record row, latent and probe visibility
    def _on_output(self, output, sample):
        output = super()._on_output(output, sample)
        pose = self._pose(output)
        own = self.sam3d_rotations[-1] if self.flip is not None else pose["rotation"]
        self.current = {
            "row": {
                "frame": sample.get("name"),
                **pose,
                **self._camera(output, sample),
                "sam3d_rotation": own,
            },
            "latent": _array(output["latent_stage1"]["shape"]).astype(np.float32),
        }
        if self.head is not None:
            cells = self.method.slat["coords"][:, 1:].cpu().numpy().astype(np.int64)
            self.current["probe"] = self.head.detach(cells)
        return output

    # Probe units seen and their side
    def _seen_units(self):
        probe, result = self.seen["probe"], self.current["probe"]
        stage = int(probe["stage"])
        visible = result[stage]["visibility"] >= probe["threshold"]
        return result[stage]["tokens"][visible], SIDES[stage]

    # Cells whose probe unit is seen
    def _probe_seen(self, cells):
        seen, side = self._seen_units()
        units = np.ravel_multi_index((cells // (voxel_lib.GRID // side)).T, (side,) * 3)
        return voxel_lib.keys(cells[np.isin(units, seen)])

    # Empty cells of seen units
    def _probe_carved(self, cells):
        seen, side = self._seen_units()
        size = voxel_lib.GRID // side
        corners = np.stack(np.unravel_index(seen, (side,) * 3), 1) * size
        offsets = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), -1).reshape(-1, 3)
        inside = (corners[:, None] + offsets[None]).reshape(-1, 3)
        return np.setdiff1d(voxel_lib.keys(inside), voxel_lib.keys(cells))

    # Seen, carved and voted cells
    def _observed(self, folder, cells, frame, pose, labels):
        carved, margin = np.empty(0, np.int64), None
        # a frame without its cast sees and carves nothing
        skipped = self.offline and labels is None
        if skipped:
            seen = np.empty(0, np.int64)
        elif self.seen["source"] == "probe":
            seen = self._probe_seen(cells)
        else:
            seen = voxel_lib.keys(cells[labels["cell_labels"] == vis.SEEN])
        if not skipped and self.seen["ray_cast"] == "probe":
            carved = self._probe_carved(cells)
        elif not skipped and self.seen["ray_cast"] in CASTS:
            margin = self.noise.half_distance()
            occupancy = np.zeros((voxel_lib.GRID,) * 3, bool)
            occupancy[tuple(cells.T)] = True
            carved = vis.raycast(frame, occupancy, pose, margin=margin)[2]
        return {
            "seen": seen,
            "carved": carved,
            "predicted": voxel_lib.keys(voxel_lib.load(folder, "raw")),
            "free": self.memory.free_cells(),
            "margin": margin,
        }

    # Record one accepted frame
    def _record(self, observed, keys):
        self.evidence.predict(observed["predicted"], observed["free"])
        self.evidence.observe(observed["seen"], observed["carved"])
        start = keys if self.fill is None else self.fill
        self.fill = sculpting.update_fill(start, keys, observed["seen"], self.fill_side)

    # Records from the most agreed frame
    def _anchor(self):
        keys = [c["keys"] for c in self.candidates]
        agreement = [
            np.mean([np.intersect1d(a, b).size / np.union1d(a, b).size for b in keys if b is not a])
            if len(keys) > 1
            else 1.0
            for a in keys
        ]
        anchor = self.candidates[int(np.argmax(agreement))]
        self.anchor = anchor["name"]
        self.accepted = anchor["keys"]
        self._record(anchor, anchor["keys"])
        self.memory.update(self._held(anchor["keys"]), anchor["latent"])
        print(f"burn-in agreement {np.round(agreement, 3)}, anchor {self.anchor}")
        return anchor

    # Pull the next frame's pose toward this frame's
    def _guide_next(self, method):
        if self.guidance["strength"] > 0:
            method.pose_guidance = {
                "strength": float(self.guidance["strength"]),
                "latent": self._carried(method, self.guidance["groups"]),
            }

    # Tokens held: the record's certain ones, as many at random among the shape's, or a coin each
    def _held(self, keys):
        certain = self.evidence.tokens(self.hold["c_max"], self.hold["token_cells"])
        if self.hold["select"] == "evidence":
            return certain
        # every token of the grid, one chance in two
        if self.hold["select"] == "coin":
            return self.coin.random(len(certain)) < 0.5
        occupied = np.zeros(len(certain), bool)
        occupied[sculpting.cell_tokens()[keys]] = True
        # the shape's tokens first, each group in the fixed order
        order = np.argsort(self.priority + ~occupied * len(certain))
        chosen = np.zeros(len(certain), bool)
        chosen[order[: int(certain.sum())]] = True
        return chosen

    # Hold the certain tokens next
    def _hold_next(self, method):
        if self.memory.mask.any():
            method.warm_start["hold"] = {
                "latent": torch.as_tensor(self.memory.latent),
                "mask": torch.as_tensor(self.memory.mask)[None, :, None],
                "t0": self.hold["t0"],
            }

    # Label, gate, update the record, hold the certain tokens
    def _on_frame(self, method):
        row, latent = self.current["row"], self.current["latent"]
        name = row["frame"]
        self.labeler.folder = self.artifact_root / method.name / self.sequence
        folder = self.labeler.folder / name
        if self.memory is None:
            self.memory = sculpting.Memory(latent.shape, self.release_frames)
            # order the random hold draws its tokens in, fixed over the video
            rng = np.random.default_rng(int(self.hold["seed"]))
            self.priority = rng.permutation(latent.shape[1])
            # draws of the coin hold, new on every frame
            self.coin = rng
        cells = voxel_lib.load(folder, "processed")
        if self.head is not None:
            result = self.current["probe"]
            keys = {f"stage{s}_{k}": result[s][k] for s in SIDES for k in ("tokens", "visibility")}
            np.savez_compressed(folder / "probe.npz", **keys)
        numbers, frame, pose, labels = {}, None, None, None
        burning = len(self.rows) < self.burn_in
        if self.offline:
            frame = self.labeler._load_pointmap(row)
        # a frame the dataset gives no usable depth cannot be cast
        cast = self.offline and bool(np.isfinite(frame.scale))
        if cast:
            start = self.labeler._get_sam3d_pose(row, self.labeler._pose_units(row))
            numbers, labels, _ = self.labeler._label_frame(
                frame, cells, start, self.noise, self.seen, name
            )
            np.savez_compressed(folder / "visibility.npz", **labels)
            pose = (labels["rotation"], labels["translation"], float(labels["scale"]))
        if self.offline:
            numbers["cast"] = cast

        # gate on the past or the last accepted frame
        keys = voxel_lib.keys(cells)
        last = self.accepted
        numbers["agreement"] = (
            np.intersect1d(keys, last).size / np.union1d(keys, last).size
            if last is not None
            else None
        )
        if self.gate == "vsd" and not burning and cast:
            past = [r["vsd"] for r in self.rows if "vsd" in r]
            added = not past or bool(numbers["vsd"] >= sculpting.dynamic_gate(past))
        elif self.gate == "agreement" and not burning:
            agreement = numbers["agreement"]
            added = agreement is None or agreement >= self.agreement_min
        else:
            added = True
        # without its cast a frame updates nothing
        if self.offline and not cast and not burning:
            added = False
        if added:
            observed = self._observed(folder, cells, frame, pose, labels)
            numbers["margin"] = observed["margin"]
        if burning:
            # keep the burn-in frame
            self.candidates.append(
                {
                    **observed,
                    "name": name,
                    "keys": keys,
                    "latent": latent,
                    "start": method.ss["latents"]["shape"].clone(),
                    "slat": {"coords": method.slat["coords"], "feats": method.slat["feats"]},
                }
            )
            released = new = dropped = 0
        else:
            if added:
                self.accepted = keys
                self._record(observed, keys)
            # release, then hold the certain tokens
            residual = method.hold_residual
            released = self.memory.release(residual) if self.release else 0
            new, dropped = self.memory.update(self._held(keys), latent)
            if self.texture["hold"] != "none" and added:
                self._hold_texture(method, method.slat, observed["seen"])
        self.evidence.save(folder / "evidence.npz")
        if self.texture["hold"] in ("gate", "both"):
            coords = method.slat["coords"][:, 1:].cpu().numpy()
            flat = np.ravel_multi_index(coords.T, (voxel_lib.GRID,) * 3)
            certainty = self.texture_record.certainty(flat)
            np.savez_compressed(folder / "texture.npz", cells=flat, certainty=certainty)
        sculpt = self.evidence.sculpt(self.sculpt_views)
        self.rows.append(
            {
                **numbers,
                "added": added,
                "held": int(self.memory.mask.sum()),
                "new": new,
                "released": released,
                "dropped": dropped,
                "sculpt": len(sculpt),
            }
        )
        vsd = (
            f"VSD {numbers['vsd']:.3f} "
            if "vsd" in numbers
            else "no depth "
            if self.offline
            else ""
        )
        state = "burn-in" if burning else "added" if added else "rejected"
        print(
            f"{name}  {vsd}{state}  "
            f"held {self.memory.mask.sum()} new {new} released {released}  sculpt {len(sculpt)}"
        )

        # start the next from the anchor
        if burning:
            if len(self.rows) < self.burn_in:
                return
            anchor = self._anchor()
            super()._on_frame(method)
            self._guide_next(method)
            if "shape" in method.warm_start["latent"]:
                method.warm_start["latent"]["shape"] = anchor["start"]
            if self.texture["hold"] != "none":
                self._hold_texture(method, anchor["slat"], anchor["seen"])
            self._hold_next(method)
            return

        # next frame from this one if accepted, its certain tokens held
        if added:
            super()._on_frame(method)
            self._guide_next(method)
        self._hold_next(method)

    # next stage 2 holds this frame's certain cells, or gates every cell
    def _hold_texture(self, method, slat, seen):
        coords, feats = slat["coords"], slat["feats"]
        flat = np.ravel_multi_index(coords[:, 1:].cpu().numpy().T, (voxel_lib.GRID,) * 3)
        if self.texture["hold"] in ("gate", "both"):
            pipeline = method.load()
            mean, std = pipeline.slat_mean.to(feats.device), pipeline.slat_std.to(feats.device)
            normalised = ((feats.float() - mean) / std).cpu().numpy()
            rows = np.isin(flat, seen)
            self.texture_record.observe(flat[rows], normalised[rows])
            gate = {"after": self.head.stage2_after, "times": self._gate_times}
            method.slat_hold = {"coords": coords, "feats": feats, "gate": gate}
            return
        held = torch.as_tensor(
            self.evidence.certain(self.hold["c_max"])[flat], device=coords.device
        )
        method.slat_hold = {"coords": coords[held], "feats": feats[held]} if held.any() else None

    # hold time per cell, tau_max (1 - p) c
    def _gate_times(self, coords):
        cells = coords[:, 1:].cpu().numpy().astype(np.int64)
        tokens, visibility = self.head.stage2_now()
        units = np.ravel_multi_index((cells // 2).T, (SIDES[2],) * 3)
        order = np.argsort(tokens)
        at = np.clip(np.searchsorted(tokens[order], units), 0, len(tokens) - 1)
        found = tokens[order][at] == units
        p = np.where(found, visibility[order][at], 1.0)
        flat = np.ravel_multi_index(cells.T, (voxel_lib.GRID,) * 3)
        times = self.texture["tau_max"] * (1 - p) * self.texture_record.certainty(flat)
        if self.texture["hold"] == "both":
            times[self.evidence.certain(self.hold["c_max"])[flat]] = np.inf
        return times

    # Write the object and its mesh, record the settings
    def _on_sequence(self, options, method, frames):
        setting = super()._on_sequence(options, method, frames)
        method.pose_guidance = None
        # anchor of a short video
        if self.anchor is None and self.candidates:
            self._anchor()
        for frame, row in zip(frames, self.rows):
            frame.update(row)
        folder = self.artifact_root / method.name / self.sequence
        sculpt = self.evidence.sculpt(self.sculpt_views)
        fill = self.evidence.fill(self.fill, sculpt)
        shape = folder / "object"
        shape.mkdir(exist_ok=True)
        np.savez_compressed(shape / "cells.npz", sculpt=sculpt, fill=fill)
        # last accepted frame's mesh cut to sculpt and fill
        last = [f for f in frames if f["added"]][-1]["frame"]
        mesh_lib.write_cut(folder / last, shape, np.concatenate([sculpt, fill]))
        print(
            f"object {len(sculpt)} sculpt cells and {len(fill)} fill cells, "
            f"{sum(r['added'] for r in self.rows)} of {len(self.rows)} frames added"
        )
        return {
            **setting,
            "raw_run": self.raw_run,
            "sculpting": {
                "burn_in": {"frames": self.burn_in, "anchor": self.anchor},
                "evidence": self.record,
                "hold": self.hold,
                "release": self.release,
                "release_frames": self.release_frames,
                "sculpt_views": self.sculpt_views,
                "texture": self.texture,
                "ray_cast": self.seen["ray_cast"],
                "seen_source": self.seen["source"],
                "gate": self.gate,
                "guidance": self.guidance,
                "probe": self.seen["probe"] if self.seen["source"] == "probe" else None,
                "margin_cells": next(
                    (r["margin"] for r in reversed(self.rows) if r.get("margin") is not None), None
                ),
            },
        }

    # Main run
    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        self.sequence = str(options["sequence"])
        self.raw_run = options["raw_run"]
        self.seen = dict(options["seen"])
        self.record = dict(options["evidence"])
        self.hold = dict(options["hold"])
        if self.hold["select"] not in ("evidence", "random", "coin"):
            raise ConfigError(
                f"hold select {self.hold['select']!r} is not evidence, random or coin"
            )
        self.release = bool(options["release"]["enabled"])
        self.release_frames = int(options["release"]["frames"])
        self.sculpt_views = int(options["sculpt_views"])
        self.burn_in = int(options["burn_in"])
        self.candidates, self.anchor = [], None
        self.texture = dict(options["texture"])
        self.guidance = {
            "strength": float(options["guidance"]["strength"]),
            "groups": list(options["guidance"]["groups"]),
        }
        if self.texture["hold"] not in ("certain", "gate", "both", "none"):
            raise ConfigError(
                f"texture hold {self.texture['hold']!r} is not certain, gate, both or none"
            )
        if self.texture["hold"] in ("gate", "both") and self.seen["source"] != "probe":
            raise ConfigError("the texture gate reads the stage 2 probe, set seen.source to probe")
        self.texture_record = sculpting.TextureRecord(int(self.texture["full_looks"]))
        self.evidence = Evidence(**self.record)
        self.memory, self.rows, self.current, self.head = None, [], None, None
        self.accepted = None
        # fill memory and its unit side, the probe's
        self.fill, self.fill_side = None, SIDES[int(self.seen["probe"]["stage"])]
        self.gate = str(options["gate"])
        self.agreement_min = float(options["agreement_min"])
        if self.gate not in ("vsd", "agreement", "none"):
            raise ConfigError(f"gate {self.gate!r} is not vsd, agreement or none")
        cast = self.seen["ray_cast"]
        if cast not in ("probe", *CASTS, "none"):
            raise ConfigError(f"ray_cast {cast!r} is not probe, fitted, sam3d_pose or none")
        if cast == "probe" and self.seen["source"] != "probe":
            raise ConfigError("ray_cast probe carves from the probe, set seen.source to probe")
        # labeling against the recorded run's noise model, for the offline options only
        self.offline = self.seen["source"] == "fit" or cast in CASTS or self.gate == "vsd"
        if self.offline and cast not in CASTS:
            raise ConfigError(
                "the offline options cast from a pose, set ray_cast to fitted or sam3d_pose"
            )
        self.labeler = self._labeler(cfg, subset, self.sequence)
        print(
            f"sculpting {self.sequence}, seen from {self.seen['source']}, carved by {cast}, "
            f"release {'on' if self.release else 'off'}, burn-in {self.burn_in}, "
            f"texture hold {self.texture['hold']}, pose guidance {self.guidance['strength']} "
            f"on {self.guidance['groups']}"
        )
        return super().run(cfg, **kwargs)

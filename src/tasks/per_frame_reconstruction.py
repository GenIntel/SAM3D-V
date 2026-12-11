"""
Per frame runner.

Feeds the frames of a sequence to a method one after another and writes the pose of every frame
into one record. The record is what the temporal views and the consistency measurements read.

Controlled what to save via config/tasks/sam3d_per_frame.yaml

Everything lands under <dataset.root_dir>/eval/per_frame_reconstruction/

    <task>.<subset>.<run_id>.json           the record, pose of every frame
    <task>.<subset>.<run_id>.config.yaml    the resolved config that produced it
    <run_id>/<method>/<sequence>/<frame>/   the files the save block enabled
    <run_id>/<method>/attention_stage1_weights.npz   the stage 1 block projections
    <run_id>/<method>/attention_stage2_weights.npz   the stage 2 block projections

    sam3dv infer -c tasks/sam3d_per_frame
"""

import socket
import uuid
from datetime import UTC, datetime

import numpy as np

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from lib import mesh as mesh_lib


# tensor to a plain array, off the gpu
def _array(value):
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)


# the frames keeping every block, spread evenly and always including the first
def _full_frames(names, count):
    if not names or count <= 0:
        return set()
    if count >= len(names):
        return set(names)
    picked = np.linspace(0, len(names) - 1, count).astype(int)
    return {names[i] for i in picked}


@TASKS.register("per_frame_reconstruction")
class PerFrameReconstructionTask(BaseTask):
    """One reconstruction per frame of a sequence, saved so the viewers can read it back."""

    required_modalities = ("rgb", "mask")
    dataset_kind = "sample"

    # the pose fields every pose view reads
    @staticmethod
    def _pose(output):
        return {
            "rotation": _array(output["rotation"]).reshape(-1).tolist(),
            "translation": _array(output["translation"]).reshape(-1).tolist(),
            "scale": _array(output["scale"]).reshape(-1).tolist(),
            "downsample_factor": output.get("downsample_factor"),
        }

    # the camera the model assumed for this frame
    @staticmethod
    def _camera(output, sample):
        intrinsics = output.get("intrinsics")
        rgb = sample.get("rgb")
        return {
            "intrinsics": None if intrinsics is None else _array(intrinsics).reshape(3, 3).tolist(),
            "image_size": None if rgb is None else list(np.asarray(rgb).shape[:2]),
        }

    # the block and time grid the method was configured with
    @staticmethod
    def _attention_grid(method):
        return {
            stage: dict(getattr(method, f"{stage}_args", {}) or {})
            for stage in ("stage1", "stage2")
        }

    # the full grid on a swept frame, the one pair everywhere else, nothing unsaved
    @staticmethod
    def _set_attention(method, grid, attention, is_full, save):
        block, time = attention.get("block"), attention.get("time")
        for stage, args in grid.items():
            live = getattr(method, f"{stage}_args", None)
            if live is None:
                continue
            live.clear()
            if not args or not save.get(f"attention_{stage}"):
                continue
            live.update(args)
            if not is_full and block is not None:
                live["blocks"] = [int(block)]
                live["times"] = [float(time)] if time is not None else args["times"]

    # what produced this record
    @staticmethod
    def _provenance(method):
        return {
            "method": method.name,
            "run": dict(method.run_args),
            "overrides": dict(method.overrides),
            "attention_stage1": dict(getattr(method, "stage1_args", {})),
            "attention_stage2": dict(getattr(method, "stage2_args", {})),
            "pose_decoder": getattr(method, "pose_decoder", ""),
            "host": socket.gethostname(),
        }

    # writes one stage's cross attention
    @staticmethod
    def _save_attention(attention, out_dir, name, weights_name, coords=True):
        np.savez(
            out_dir / f"{name}.npz",
            context=_array(attention["context"]),
            **{key: _array(value) for key, value in attention["inputs"].items()},
        )
        if coords:
            np.save(out_dir / f"{name}_coords.npy", _array(attention["coords"]))
        weights = out_dir.parents[1] / weights_name
        if not weights.exists():
            np.savez(weights, **{key: _array(value) for key, value in attention["weights"].items()})

    # writes the outputs the save block enables
    @staticmethod
    def _save_artifacts(output, save, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        if save.get("voxels"):
            np.save(out_dir / "coords_raw.npy", _array(output["coords_original"]))
            np.save(out_dir / "coords_processed.npy", _array(output["coords"]))
        if save.get("pointmap"):
            np.save(out_dir / "pointmap.npy", _array(output["pointmap"]))
        if save.get("pointmap_colors"):
            np.save(out_dir / "pointmap_colors.npy", _array(output["pointmap_colors"]))
        if save.get("splat") and output.get("gs") is not None:
            output["gs"].save_ply(str(out_dir / "splat.ply"))
        if save.get("mesh") and output.get("glb") is not None:
            mesh_lib.save_glb(out_dir, output["glb"])
        for stage, coords in (("attention_stage1", False), ("attention_stage2", True)):
            if save.get(stage) and output.get(stage) is not None:
                PerFrameReconstructionTask._save_attention(
                    output[stage], out_dir, stage, f"{stage}_weights.npz", coords=coords
                )
        for stage in ("latent_stage1", "latent_stage2", "condition_input"):
            if save.get(stage) and output.get(stage) is not None:
                np.savez(
                    out_dir / f"{stage}.npz",
                    **{key: _array(value) for key, value in output[stage].items()},
                )

    # hook before each frame is sampled
    def _on_sample(self, method, sample):
        pass  # not implemented, override in subclasses

    # hook on each output, before it is recorded
    def _on_output(self, output, sample):
        return output  # not implemented, override in subclasses

    # hook after each frame
    def _on_frame(self, method):
        pass  # not implemented, override in subclasses

    # hook after the sequence
    def _on_sequence(self, options, method, frames):
        return {}  # not implemented, override in subclasses

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = options.get("sequence")
        save = dict(options.get("save") or {})

        attention = dict(options.get("attention") or {})

        methods = self.resolve_methods(cfg, default=("sam3d",))
        named = {"sequences": (sequence,)} if sequence else {}
        dataset = self.build_dataset(cfg, subset=subset, methods=methods, **named)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        artifact_root = self.output_dir(cfg) / run_id
        # run folder the hooks write beside
        self.artifact_root = artifact_root
        full = _full_frames(dataset.frame_names(sequence), attention.get("full_frames", 0))

        results = []
        for method in methods:
            method.load()
            grid = self._attention_grid(method)
            provenance = self._provenance(method)
            frames, skipped, layout1, layout2 = [], 0, None, None
            for sample in dataset:
                if sequence and sample.get("sequence") != sequence:
                    continue
                self._set_attention(method, grid, attention, sample.get("name") in full, save)
                self._on_sample(method, sample)
                output = method.predict_object(sample)
                if output is None:
                    skipped += 1
                    continue
                output = self._on_output(output, sample)
                stage1 = output.get("attention_stage1")
                if stage1:
                    layout1 = {"streams": stage1["layout"], "pose_tokens": stage1["pose_tokens"]}
                stage2 = output.get("attention_stage2")
                if stage2:
                    layout2 = stage2["layout"]
                frames.append(
                    {
                        "sequence": sample.get("sequence"),
                        "frame": sample.get("name"),
                        **self._pose(output),
                        **self._camera(output, sample),
                        **(output.get("pointmap_norm") or {}),
                    }
                )
                if any(save.values()):
                    self._save_artifacts(
                        output,
                        save,
                        artifact_root
                        / method.name
                        / str(sample.get("sequence"))
                        / str(sample.get("name")),
                    )
                self._on_frame(method)
                # drop the frame's tensors before the next one runs
                del output
            if not frames and not skipped:
                raise ConfigError(f"no frames for sequence {sequence!r} in subset {subset!r}")
            results.append(
                {
                    "method": method.name,
                    "n_frames": len(frames),
                    "n_skipped": skipped,
                    "provenance": provenance,
                    **({"attention": attention} if attention else {}),
                    **({"full_frames": sorted(full)} if full else {}),
                    **({"attention_stage1_layout": layout1} if layout1 else {}),
                    **({"attention_stage2_layout": layout2} if layout2 else {}),
                    **self._on_sequence(options, method, frames),
                    "frames": frames,
                }
            )

        payload = {"sequence": sequence, "saved": save, "results": results}
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {
            "sequence": sequence,
            "run_id": run_id,
            "results": [{k: v for k, v in r.items() if k != "frames"} for r in results],
        }

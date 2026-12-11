"""
MV-SAM3D over one sequence.

Fuses frames of a sequence into one object with MV-SAM3D (Li et al. 2026), its own code run
unchanged: Depth Anything 3 gives every view's pointmap and camera, then at every flow step SAM3D
runs once per view, the shape velocities fused by attention entropy and visibility, the pose taken
from the first view. The frames are the dataset's, every `dataset.frame_stride`-th: all of them,
or `views` of them picked by `selection`, spread evenly, drawn at random, or SAM3D's best or worst
frames by their shape accuracy in a measurement cache, kept in time order.

Everything lands under <dataset.root_dir>/eval/mv_sam3d/

    mv_sam3d.<subset>.<run_id>.json            the record, the fused frames and the object's pose
    mv_sam3d.<subset>.<run_id>.config.yaml     the resolved config that produced it
    <run_id>/<sequence>/input/                 the fused frames, images/<i>.png and mask/<i>.png
    <run_id>/<sequence>/da3/                   Depth Anything 3's pointmaps and cameras
    <run_id>/<sequence>/visualization/         MV-SAM3D's own outputs
    <run_id>/<sequence>/object/                the object's cells and mesh, as a per frame frame

    sam3dv infer -c tasks/mv_sam3d
"""

import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from lib import measurement as measure
from lib import mesh as mesh_lib
from methods.sam3d import SAM3DMethod

# mask folder MV-SAM3D reads beside images/
MASKS = "mask"
# ways the fused frames are picked
SELECTIONS = ("even", "random", "best", "worst")


# a measured row's shape accuracy per frame
def _accuracy(path):
    saved = json.loads(Path(path).read_text())
    series = saved["series"]
    regions = {key.split("_")[1] for key in series if key.startswith("acc_")}
    key = f"acc_{measure.main_region(regions)}_f_{measure.TAU}"
    return dict(zip(saved["signature"][0], series[key]))


# the frames fused, in time order
def _picked(frames, views, selection, seed, accuracy=None):
    if not views or views >= len(frames):
        return frames
    if selection == "even":
        chosen = np.linspace(0, len(frames) - 1, views).round().astype(int)
    elif selection == "random":
        chosen = np.random.default_rng(seed).choice(len(frames), views, replace=False)
    else:
        values = np.array([accuracy.get(name, np.nan) for name, _ in frames], np.float64)
        ranked = [i for i in np.argsort(values) if np.isfinite(values[i])]
        chosen = ranked[-views:] if selection == "best" else ranked[:views]
    return [frames[i] for i in sorted(chosen)]


# run one step, its output streamed
def _call(command, cwd, env=None):
    print("  $", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


@TASKS.register("mv_sam3d")
class MVSAM3DTask(BaseTask):
    """One object fused from several frames of a sequence by MV-SAM3D."""

    required_modalities = ("rgb", "mask")
    dataset_kind = "sample"

    # every frame of the sequence with a mask, as SAM3D gets it
    def _frames(self, cfg, subset, sequence):
        frames = []
        for sample in self.build_dataset(cfg, subset=subset, sequences=(sequence,)):
            if sample.get("sequence") != sequence:
                continue
            rgba = SAM3DMethod._rgba(sample["rgb"], sample["mask"])
            if rgba[..., 3].any():
                frames.append((str(sample["name"]), rgba))
        return sorted(frames, key=lambda frame: frame[0])

    # the fused frames written as MV-SAM3D reads them, numbered in time order
    @staticmethod
    def _write_input(frames, folder):
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / MASKS).mkdir(exist_ok=True)
        for index, (_, rgba) in enumerate(frames):
            Image.fromarray(rgba[..., :3]).save(folder / "images" / f"{index}.png")
            Image.fromarray(rgba).save(folder / MASKS / f"{index}.png")

    # the object's cells, mesh and pose from MV-SAM3D's outputs
    @staticmethod
    def _object(outputs, folder):
        folder.mkdir(parents=True, exist_ok=True)
        params = np.load(outputs / "params.npz")
        np.save(folder / "coords_processed.npy", params["coords"])
        mesh_lib.save_glb(folder, trimesh.load(outputs / "result.glb", force="mesh"))
        pose = {key: params[key].reshape(-1).tolist() for key in ("rotation", "translation")}
        pose["scale"] = params["scale"].reshape(-1).tolist()
        pose["downsample_factor"] = float(params["downsample_factor"])
        return pose

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options["sequence"])
        sam3d = section(cfg, "methods", "sam3d")
        weights = Path(sam3d["pipeline"]).resolve().parent
        code = Path(options["code"]).resolve()

        frames = self._frames(cfg, subset, sequence)
        if not frames:
            raise ConfigError(f"no frames for sequence {sequence!r} in subset {subset!r}")
        selection = options["selection"]
        if selection not in SELECTIONS:
            raise ConfigError(f"selection {selection!r} is not one of {SELECTIONS}")
        if selection in ("best", "worst") and not options.get("scores"):
            raise ConfigError(f"selection {selection!r} needs tasks.mv_sam3d.scores")
        accuracy = _accuracy(options["scores"]) if options.get("scores") else {}
        seed = sam3d["run"]["seed"]
        picked = _picked(frames, options.get("views"), selection, seed, accuracy)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        work = (self.output_dir(cfg) / run_id / sequence).resolve()
        print(f"{sequence}: {len(picked)} of {len(frames)} frames fused, run {run_id}")

        # input frames and DA3's cameras
        self._write_input(picked, work / "input")
        da3 = ["conda", "run", "--no-capture-output", "-n", options["da3_env"], "python", "-u"]
        da3 += [code / "scripts" / "run_da3.py", "--image_dir", work / "input" / "images"]
        da3 += ["--output_dir", work / "da3", "--model_path", options["da3_model"], "--no_vis"]
        _call(da3, code)

        # MV-SAM3D on the SAM3D weights
        (work / "checkpoints").mkdir(exist_ok=True)
        link = work / "checkpoints" / weights.name
        if not link.exists():
            link.symlink_to(weights)
        env = {**os.environ, "PYTHONPATH": f"{code}{os.pathsep}{code / 'notebook'}"}
        command = [sys.executable, "-u", code / "run_inference_weighted.py"]
        command += ["--input_path", work / "input", "--mask_prompt", MASKS]
        command += ["--model_tag", weights.name, "--seed", sam3d["run"]["seed"]]
        command += ["--da3_output", work / "da3" / "da3_output.npz"]
        command += ["--stage2_weight_source", options["weight_source"]]
        _call(command, work, env)

        outputs = next((work / "visualization").glob(f"input/{MASKS}/*"))
        pose = self._object(outputs, work / "object")
        payload = {
            "sequence": sequence,
            "results": [
                {
                    "method": self.name,
                    "views": options.get("views"),
                    "selection": selection,
                    "accuracy": {name: accuracy.get(name) for name, _ in picked},
                    "weight_source": options["weight_source"],
                    "frames": [name for name, _ in frames],
                    "fused": [name for name, _ in picked],
                    "outputs": str(outputs.relative_to(work)),
                    **pose,
                }
            ],
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {"sequence": sequence, "run_id": run_id, "fused": len(picked)}

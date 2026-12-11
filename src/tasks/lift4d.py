"""
Lift4D over one sequence.

Runs Lift4D (Litman et al. 2026), its own code unchanged in its own env, on the frames of a sequence
as an in the wild video: the full photos with the dataset's masks in place of SAM 3's, in time
order. Its three steps run as its README runs them: causal SAM 3D per frame with Depth Anything 3
depth, the deformable geometry fit, the appearance fit with Stable Zero123 guidance. Each step is
skipped when its output exists, so a run cut short continues at the step it stopped in. Then
tools/lift4d_export.py rebuilds the final model and writes its canonical Gaussians as the object:
a vertex coloured mesh fused from depth and colour renders of them and the cells its surface
passes through, in SAM 3D's frame 0 object box. Every frame's deformed Gaussians become a per
frame frame: the canonical mesh carried by the deformation, its cells, and the frame's smoothed
SAM 3D transform as its pose.

Everything lands under <dataset.root_dir>/eval/lift4d/

    lift4d.<subset>.<run_id>.json                 the record, the frames and the object's pose
    lift4d.<subset>.<run_id>.config.yaml          the resolved config that produced it
    <run_id>/<sequence>/input/<sequence>/         frames/frame_NNNNNN.png, masks/..._gt.png
    <run_id>/<sequence>/sam3d_output/             causal SAM 3D per frame and Depth Anything 3
    <run_id>/<sequence>/lift4d/                   the geometry and appearance models
    <run_id>/<sequence>/export/                   canonical and per frame Gaussians, transforms
    <run_id>/<sequence>/object/                   the object's cells and mesh, as a per frame frame
    <run_id>/<sequence>/steps.json                every step's seconds and host
    per_frame_reconstruction/per_frame_reconstruction.<subset>.<run_id>.json
                                                  every frame's pose, in the per frame runner's form
    per_frame_reconstruction/<run_id>/lift4d/<sequence>/<frame>/
                                                  every frame's cells and mesh

    sam3dv infer -c tasks/lift4d
"""

import json
import os
import socket
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from lib import mesh as mesh_lib

# the per frame layout's task name
PER_FRAME = "per_frame_reconstruction"
# Lift4D's frame and mask names in its custom layout
FRAME = "frame_{:06d}"
# the checkpoint folder of a model after a number of iterations
CHECKPOINT = "deform_gs/iteration_{}"


# run one step, its output streamed
def _call(command, cwd, env):
    print("  $", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


# a flag list from a config mapping, true as a bare flag
def _flags(options):
    flags = []
    for key, value in options.items():
        if value is True:
            flags.append(f"--{key}")
        elif value is not False and value is not None:
            flags += [f"--{key}", value]
    return flags


# cells in the per frame runner's file form
def _coords(cells):
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    return np.concatenate([np.zeros((len(cells), 1), np.int64), cells], axis=1).astype(np.int32)


# one exported state written as a per frame frame
def _write_frame(folder, cells, verts, faces, colors):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "coords_processed.npy", _coords(cells))
    mesh_lib.save(folder, verts, faces, colors)


@TASKS.register("lift4d")
class Lift4DTask(BaseTask):
    """A deformable Gaussian model of a sequence by Lift4D, its canonical Gaussians the object."""

    required_modalities = ("rgb", "mask")
    dataset_kind = "sample"

    # every frame of the sequence with a mask, its photo and mask
    def _frames(self, cfg, subset, sequence):
        frames = []
        for sample in self.build_dataset(cfg, subset=subset, sequences=(sequence,)):
            if sample.get("sequence") != sequence:
                continue
            mask = np.asarray(sample["mask"])
            mask = (mask[..., -1] if mask.ndim == 3 else mask) > 0
            if mask.any():
                rgb = np.asarray(sample["rgb"], np.uint8)[..., :3]
                frames.append((str(sample["name"]), rgb, mask))
        return sorted(frames, key=lambda frame: frame[0])

    # the frames and masks as Lift4D's custom dataset reads a video
    @staticmethod
    def _write_input(frames, folder, mask_name):
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        for index, (_, rgb, mask) in enumerate(frames):
            stem = FRAME.format(index)
            Image.fromarray(rgb).save(folder / "frames" / f"{stem}.png")
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
            mask_image.save(folder / "masks" / f"{stem}_{mask_name}.png")

    # the run of this sequence a previous job left without a record, or a new one
    def _run_id(self, cfg, subset, sequence):
        root = self.output_dir(cfg)
        unfinished = [
            folder.parent.name
            for folder in sorted(root.glob(f"*/{sequence}"))
            if not (root / f"{self.name}.{subset}.{folder.parent.name}.json").exists()
        ]
        if unfinished:
            return unfinished[-1], True
        return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6], False

    # one step run unless its output exists, its time kept
    @staticmethod
    def _step(name, done, command, cwd, env, steps, path):
        if done():
            print(f"  {name}: output exists, skipped")
            return
        start = time.time()
        _call(command, cwd, env)
        if not done():
            raise ConfigError(f"{name} ended without its output")
        steps[name] = {"seconds": time.time() - start, "host": socket.gethostname()}
        path.write_text(json.dumps(steps, indent=2))

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options["sequence"])
        code, env_dir = Path(options["code"]).resolve(), Path(options["env"])
        mask_name = options["mask_name"]

        frames = self._frames(cfg, subset, sequence)
        if not frames:
            raise ConfigError(f"no frames for sequence {sequence!r} in subset {subset!r}")
        run_id, resumed = self._run_id(cfg, subset, sequence)
        work = (self.output_dir(cfg) / run_id / sequence).resolve()
        print(f"{sequence}: {len(frames)} frames, run {run_id}" + (" resumed" if resumed else ""))

        # the video as Lift4D reads it, and the env it runs in
        video = work / "input" / sequence
        if not (video / "masks" / f"{FRAME.format(len(frames) - 1)}_{mask_name}.png").exists():
            self._write_input(frames, video, mask_name)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PATH=f"{env_dir / 'bin'}{os.pathsep}{env['PATH']}", CUDA_HOME=str(env_dir))
        env.update(PYTHONNOUSERSITE="1", HOME=str(Path(options["home"]).resolve()))
        if options["offline"]:
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        python = env_dir / "bin" / "python"
        steps_path = work / "steps.json"
        steps = json.loads(steps_path.read_text()) if steps_path.exists() else {}

        # causal SAM 3D per frame, Depth Anything 3 first
        data = ["--dataset", "custom", "--object_name", video, "--mask_name", mask_name]
        sam3d = work / "sam3d_output"
        tag = sam3d / f"custom_{sequence}_{mask_name}"

        def causal_done():
            files = [tag / FRAME.format(i) / "obj_transform.json" for i in range(len(frames))]
            return all(f.exists() for f in files)

        command = [python, "-u", "run_inference.py", *data, "--sam3d_out", sam3d]
        command += _flags(options["causal"])
        self._step("causal", causal_done, command, code / "sam3d", env, steps, steps_path)

        # the geometry fit, then the appearance fit from its checkpoint
        models = work / "lift4d"
        data += ["--sam3d_input_dir", sam3d, "--output_dir", models]
        trainer = code / "lift4d_scgs"
        for name in ("geometry", "appearance"):
            stage = options[name]
            model = models / f"{tag.name}_{stage['deform_type']}"
            final = model / CHECKPOINT.format(stage["iterations"] + 1)
            command = [python, "-u", "train_lift4d_scgs.py", *data, *_flags(stage)]
            command += ["--vis_interval", stage["iterations"] + 2]
            self._step(name, final.exists, command, trainer, env, steps, steps_path)

        # the final model as the object and every frame's deformed state
        export = work / "export"
        export.mkdir(parents=True, exist_ok=True)
        appearance = options["appearance"]
        settings = {
            "mask_name": mask_name,
            "iteration": appearance["iterations"] + 1,
            "stage": {k: v for k, v in appearance.items() if k not in ("iterations",)},
            "opacity": options["opacity"],
            "samples": options["samples"],
            "fuse": dict(options["fuse"]),
            "carry_neighbours": options["carry_neighbours"],
        }
        settings["stage"]["iterations"] = appearance["iterations"]
        settings["stage"]["lambda_sds_rgb"] = 0.0
        (export / "settings.json").write_text(json.dumps(settings, indent=2))
        tool = Path(__file__).resolve().parents[2] / "tools" / "lift4d_export.py"
        model = models / f"{tag.name}_{appearance['deform_type']}"
        command = [python, "-u", tool, "--frames", video, "--sam3d", tag, "--model", model]
        command += ["--out", export, "--settings", export / "settings.json"]
        self._step(
            "export", (export / "export.json").exists, command, trainer, env, steps, steps_path
        )
        summary = json.loads((export / "export.json").read_text())

        # the object and every frame as per frame frames
        names = [name for name, _, _ in frames]
        obj = np.load(export / "object.npz")
        _write_frame(work / "object", obj["cells"], obj["verts"], obj["faces"], obj["colors"])
        transforms = json.loads((export / "transforms.json").read_text())
        moved = np.load(export / "frames.npz", allow_pickle=True)
        focal = transforms["focal"] / max(transforms["image_size"])
        intrinsics = [[focal, 0.0, 0.5], [0.0, focal, 0.5], [0.0, 0.0, 1.0]]
        per_frame = self.output_dir(cfg) / PER_FRAME
        folders = per_frame / run_id / self.name / sequence
        entries = []
        for slot, pose in enumerate(transforms["frames"]):
            frame = names[pose["index"]]
            verts = moved["verts"][slot]
            _write_frame(
                folders / frame, moved["cells"][slot], verts, moved["faces"], moved["colors"]
            )
            entries.append(
                {
                    "sequence": sequence,
                    "frame": frame,
                    "rotation": pose["rotation"],
                    "translation": pose["translation"],
                    "scale": [s * pose["cube_factor"] for s in pose["scale"]]
                    * (3 // len(pose["scale"])),
                    "downsample_factor": 1,
                    "intrinsics": intrinsics,
                    "image_size": transforms["image_size"],
                }
            )

        provenance = {"method": self.name, "host": socket.gethostname(), "steps": steps}
        record = per_frame / f"{PER_FRAME}.{subset}.{run_id}.json"
        record.write_text(
            json.dumps(
                {
                    "task": PER_FRAME,
                    "subset": subset,
                    "run_id": run_id,
                    "created": datetime.now(UTC).isoformat(),
                    "sequence": sequence,
                    "saved": {"voxels": True, "mesh": True},
                    "results": [
                        {
                            "method": self.name,
                            "n_frames": len(entries),
                            "n_skipped": len(frames) - len(entries),
                            "provenance": provenance,
                            "frames": entries,
                        }
                    ],
                },
                indent=2,
            )
        )

        # the object placed by frame 0's transform, its cube scaling folded into the scale
        rest = transforms["frames"][0]
        scale = [s * summary["cube_factor"] for s in rest["scale"]] * (3 // len(rest["scale"]))
        payload = {
            "sequence": sequence,
            "results": [
                {
                    "method": self.name,
                    "object": "canonical Gaussians of the appearance model",
                    "frames": names,
                    "fused": [names[pose["index"]] for pose in transforms["frames"]],
                    "rotation": rest["rotation"],
                    "translation": rest["translation"],
                    "scale": scale,
                    "downsample_factor": 1.0,
                    "per_frame": str(record.relative_to(self.output_dir(cfg))),
                    "steps": steps,
                    "export": summary,
                }
            ],
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {"sequence": sequence, "run_id": run_id, "frames": len(entries)}

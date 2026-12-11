"""
V2M4 over one sequence.

Runs V2M4 (Chen et al. 2025), its own code unchanged, on the frames of a sequence as a video: per
frame a TRELLIS mesh, a camera searched so the mesh matches the frame and the mesh moved into it,
the appearance refined, then every frame's mesh registered to the first frame's topology and one
texture optimised over the frames. The frames go in as SAM3D gets them, the photo with the mask in
alpha, in time order.

The object is the rest frame, the first frame's textured mesh, the base of V2M4's animation. Every
frame's registered mesh is taken back into the canonical box of its own re-pose, its cells the ones
its surface passes through, its colours sampled from the texture, with the re-pose as its pose in
the per frame runner's convention.

Everything lands under <dataset.root_dir>/eval/v2m4/

    v2m4.<subset>.<run_id>.json                 the record, the frames and the object's pose
    v2m4.<subset>.<run_id>.config.yaml          the resolved config that produced it
    <run_id>/<sequence>/input/<sequence>/       the frames, NNNN.png in time order
    <run_id>/<sequence>/v2m4/<sequence>/        V2M4's own outputs
    <run_id>/<sequence>/object/                 the object's cells and mesh, as a per frame frame
    per_frame_reconstruction/per_frame_reconstruction.<subset>.<run_id>.json
                                                every frame's pose, in the per frame runner's form
    per_frame_reconstruction/<run_id>/v2m4/<sequence>/<frame>/
                                                every frame's cells and mesh

    sam3dv infer -c tasks/v2m4
"""

import io
import json
import os
import shutil
import socket
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError, ContractError
from lib import mesh as mesh_lib
from lib import voxel as voxel_lib
from methods.sam3d import SAM3DMethod

# V2M4's camera field of view in degrees, render_utils.find_closet_camera_pos
FOV = 40.0
# OpenCV camera axes to the per frame runner's, x left and y up
FLIP = np.diag([-1.0, -1.0, 1.0])
# largest canonical coordinate the grid holds
HALF = 0.5 - 1e-6
# the per frame layout's task name
PER_FRAME = "per_frame_reconstruction"
# V2M4's per frame textured mesh and its per frame re-pose extrinsics
TEXTURED = "{}_texture_consistency_sample.glb"
EXTRINSICS = "extrinsics_list.pkl"


# run one step, its output streamed
def _call(command, cwd, env=None):
    print("  $", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


# the re-pose extrinsic of every processed frame, 4x4 world to OpenCV camera
def _extrinsics(path):
    import dill
    import torch

    # tensors onto the cpu
    torch.storage._load_from_bytes = lambda b: torch.load(
        io.BytesIO(b), map_location="cpu", weights_only=False
    )
    with open(path, "rb") as handle:
        return [np.asarray(e.detach().cpu(), np.float64).reshape(4, 4) for e in dill.load(handle)]


# a textured mesh subdivided until its mean edge is short, colours sampled from its texture
def _coloured(glb, edge, levels):
    verts, faces = np.asarray(glb.vertices, np.float64), np.asarray(glb.faces, np.int64)
    uv = np.asarray(glb.visual.uv, np.float64)
    image = glb.visual.material.baseColorTexture
    mean_edge = float(np.linalg.norm(verts[faces[:, [1, 2, 0]]] - verts[faces], axis=2).mean())
    for _ in range(min(levels, max(0, int(np.ceil(np.log2(mean_edge / edge)))))):
        verts, faces, extra = trimesh.remesh.subdivide(verts, faces, vertex_attributes={"uv": uv})
        uv = extra["uv"]
    colors = trimesh.visual.color.uv_to_color(uv, image)[:, :3] / 255.0
    return verts, faces, colors


# a camera frame mesh into the canonical box of its re-pose, and the pose in the runner's form
def _canonical(verts, extrinsic):
    rotation, shift = extrinsic[:3, :3], extrinsic[:3, 3]
    unit = (verts - shift) @ rotation
    reach = float(np.abs(unit).max())
    scale = reach / HALF if reach > HALF else 1.0
    turn = (FLIP @ rotation).T
    w_last = Rotation.from_matrix(turn).as_quat()
    pose = {
        "rotation": [float(w_last[3]), *map(float, w_last[:3])],
        "translation": (FLIP @ shift).tolist(),
        "scale": [scale] * 3,
        "downsample_factor": 1,
    }
    return unit / scale, pose


# cells a surface passes through, in the per frame runner's file form
def _cells(verts, faces, samples, seed):
    surface = trimesh.Trimesh(verts, faces, process=False)
    points, _ = trimesh.sample.sample_surface(surface, samples, seed=seed)
    cells = voxel_lib.unpack(np.unique(voxel_lib.vertex_keys(np.concatenate([points, verts]))))
    return np.concatenate([np.zeros((len(cells), 1), np.int64), cells], axis=1).astype(np.int32)


@TASKS.register("v2m4")
class V2M4Task(BaseTask):
    """A mesh per frame of a sequence re-posed and registered by V2M4, its rest frame the object."""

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

    # the frames as V2M4 reads a video, numbered in time order
    @staticmethod
    def _write_input(frames, folder):
        folder.mkdir(parents=True, exist_ok=True)
        names = [f"{index:04d}" for index in range(len(frames))]
        for name, (_, rgba) in zip(names, frames):
            Image.fromarray(rgba).save(folder / f"{name}.png")
        return names

    # one frame's registered mesh written as a per frame frame, and its pose
    @staticmethod
    def _frame(glb_path, extrinsic, folder, options):
        glb = trimesh.load(glb_path, force="mesh", process=False)
        verts, faces, colors = _coloured(glb, options["colour_edge"], options["colour_levels"])
        coloured = trimesh.Trimesh(verts, faces, vertex_colors=colors, process=False)
        surface = mesh_lib.from_glb(coloured)
        unit, pose = _canonical(surface["verts"], extrinsic)
        folder.mkdir(parents=True, exist_ok=True)
        cells = _cells(unit, surface["faces"], options["surface_samples"], options["seed"])
        np.save(folder / "coords_processed.npy", cells)
        mesh_lib.save(folder, unit, surface["faces"], surface["colors"])
        return pose

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options["sequence"])
        code, env_dir = Path(options["code"]).resolve(), Path(options["env"])

        frames = self._frames(cfg, subset, sequence)
        if not frames:
            raise ConfigError(f"no frames for sequence {sequence!r} in subset {subset!r}")
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        work = (self.output_dir(cfg) / run_id / sequence).resolve()
        print(f"{sequence}: {len(frames)} frames, run {run_id}")

        # the video and V2M4 on it
        names = self._write_input(frames, work / "input" / sequence)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PATH=f"{env_dir / 'bin'}{os.pathsep}{env['PATH']}", CUDA_HOME=str(env_dir))
        env.update(PYTHONNOUSERSITE="1", PWD=str(code))
        if options["offline"]:
            env["HF_HUB_OFFLINE"] = "1"
        command = [env_dir / "bin" / "python", "-u", "main.py", "--root", work / "input"]
        command += ["--output", work / "v2m4", "--model", options["model"], "--N", 1, "--n", 0]
        command += ["--skip", options["skip"], "--seed", options["seed"]]
        command += ["--blender_path", options["blender"]]
        start = time.time()
        _call(command, code, env)
        seconds = time.time() - start

        # every processed frame as a per frame frame, the first one the object
        outputs = work / "v2m4" / sequence
        extrinsics = _extrinsics(outputs / EXTRINSICS)
        last = len(names) - 1
        kept = [i for i in range(len(names)) if i % options["skip"] == 0 or i == last]
        if len(kept) != len(extrinsics):
            raise ConfigError(f"{len(extrinsics)} re-poses for {len(kept)} processed frames")
        per_frame = self.output_dir(cfg) / PER_FRAME
        folders = per_frame / run_id / self.name / sequence
        entries = []
        size = list(frames[0][1].shape[:2])
        focal = 0.5 / np.tan(np.radians(FOV) / 2)
        intrinsics = [[focal, 0.0, 0.5], [0.0, focal, 0.5], [0.0, 0.0, 1.0]]
        # a frame V2M4 left without a finite mesh
        for index in kept:
            frame = frames[index][0]
            glb = trimesh.load(outputs / TEXTURED.format(names[index]), force="mesh", process=False)
            if not np.isfinite(glb.vertices).all():
                raise ContractError(
                    f"V2M4 left non finite vertices in frame {frame}, index {index}"
                )
        for index, extrinsic in zip(kept, extrinsics):
            frame = frames[index][0]
            glb = outputs / TEXTURED.format(names[index])
            pose = self._frame(glb, extrinsic, folders / frame, options)
            entries.append(
                {"sequence": sequence, "frame": frame, **pose}
                | {"intrinsics": intrinsics, "image_size": size}
            )
        shutil.copytree(folders / entries[0]["frame"], work / "object")

        provenance = {
            "method": self.name,
            "model": options["model"],
            "skip": options["skip"],
            "seed": options["seed"],
            "host": socket.gethostname(),
        }
        per_frame_payload = {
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
        }
        record = per_frame / f"{PER_FRAME}.{subset}.{run_id}.json"
        record.write_text(json.dumps(per_frame_payload, indent=2))

        rest = entries[0]
        payload = {
            "sequence": sequence,
            "results": [
                {
                    "method": self.name,
                    "model": options["model"],
                    "skip": options["skip"],
                    "rest_frame": rest["frame"],
                    "frames": [name for name, _ in frames],
                    "fused": [entry["frame"] for entry in entries],
                    "outputs": str(outputs.relative_to(work)),
                    "per_frame": str(record.relative_to(self.output_dir(cfg))),
                    "seconds": seconds,
                    **{key: rest[key] for key in ("rotation", "translation", "scale")},
                    "downsample_factor": 1.0,
                }
            ],
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {"sequence": sequence, "run_id": run_id, "frames": len(entries)}

"""
ReconViaGen over one sequence.

Reconstructs one object from frames of a sequence with ReconViaGen (Chang et al. 2026), its own
code run unchanged in its own env through tools/reconviagen_run.py: object VGGT features condition
TRELLIS's sparse structure and structured latent flows, then every view's camera is estimated
against the generated object and the latent refined so its renders match the views. The frames are
the dataset's, every `dataset.frame_stride`-th: all of them, or `views` of them spread evenly, in
time order, each the masked object as SAM3D gets it or the full photo for ReconViaGen's own matting.
Its textured mesh becomes the object: turned into the cells' frame, centred and scaled so its
longest side spans the unit cube, voxelised on the sparse structure grid as TRELLIS voxelises a
mesh, its colours read off the baked texture at the mesh decoder's resolution.

Everything lands under <dataset.root_dir>/eval/reconviagen/

    reconviagen.<subset>.<run_id>.json         the record, the used frames and the object's pose
    reconviagen.<subset>.<run_id>.config.yaml  the resolved config that produced it
    <run_id>/<sequence>/input/images/<i>.png   the used frames, numbered in time order
    <run_id>/<sequence>/reconviagen/           ReconViaGen's outputs, its sparse structure, cameras
    <run_id>/<sequence>/object/                the object's cells and mesh, as a per frame frame

    sam3dv infer -c tasks/reconviagen
"""

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from core.base_task import TASKS
from core.config_utils import section
from core.errors import ConfigError
from lib import mesh as mesh_lib
from lib import voxel as voxel_lib
from tasks.mv_sam3d import MVSAM3DTask, _call, _picked

# what each used frame shows ReconViaGen
INPUTS = ("masked", "full")
# side of a cell of the unit cube
CELL = 1.0 / voxel_lib.GRID
# inset from the cube's faces TRELLIS clips a mesh to before voxelising it
INSET = 1e-6


# vertex colours read off the baked texture, edges split to at most edge long
def _coloured(glb, edge):
    verts, faces, source = trimesh.remesh.subdivide_to_size(
        glb.vertices, glb.faces, edge, return_index=True
    )
    _, first = np.unique(faces.ravel(), return_index=True)
    corners = glb.faces[source[first // 3]]
    weights = trimesh.triangles.points_to_barycentric(glb.vertices[corners], verts)
    uv = np.einsum("vc,vcd->vd", weights, glb.visual.uv[corners])
    image = glb.visual.material.baseColorTexture
    colors = trimesh.visual.color.uv_to_interpolated_color(uv, image)
    return trimesh.Trimesh(verts, faces, vertex_colors=colors, process=False)


# vertices centred on their box, the longest side spanning the unit cube
def _normalised(verts):
    low, high = verts.min(axis=0), verts.max(axis=0)
    centre, factor = (low + high) / 2, 1.0 / float((high - low).max())
    return (verts - centre) * factor, centre, factor


# packed cells the surface passes through, as TRELLIS voxelises a mesh
def _cells(verts, faces):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.clip(verts, -0.5 + INSET, 0.5 - INSET)),
        o3d.utility.Vector3iVector(np.asarray(faces, np.int32)),
    )
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=CELL, min_bound=(-0.5,) * 3, max_bound=(0.5,) * 3
    )
    return voxel_lib.keys(np.array([voxel.grid_index for voxel in grid.get_voxels()]))


# the first used view's camera as the normalised object's pose, p_cam = (p * s) @ M + t
def _pose(cameras, centre, factor):
    if cameras is None:
        return {"rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.0] * 3, "scale": [1.0] * 3}
    turn, shift = cameras["extrinsics"][0][:3, :3], cameras["extrinsics"][0][:3, 3]
    x, y, z, w = Rotation.from_matrix(turn.T).as_quat()
    return {
        "rotation": [float(w), float(x), float(y), float(z)],
        "translation": (turn @ centre + shift).tolist(),
        "scale": [1.0 / factor] * 3,
    }


@TASKS.register("reconviagen")
class ReconViaGenTask(MVSAM3DTask):
    """One object reconstructed from several frames of a sequence by ReconViaGen."""

    # the used frames written as ReconViaGen reads them, numbered in time order
    @staticmethod
    def _write_input(frames, folder, shown):
        folder.mkdir(parents=True, exist_ok=True)
        for index, (_, rgba) in enumerate(frames):
            image = rgba if shown == "masked" else rgba[..., :3]
            Image.fromarray(image).save(folder / f"{index}.png")

    # the object's cells, mesh and pose from ReconViaGen's outputs
    @staticmethod
    def _object(outputs, folder, edge):
        folder.mkdir(parents=True, exist_ok=True)
        result = json.loads((outputs / "result.json").read_text())
        glb = trimesh.load(outputs / result["glb"], force="mesh")
        surface = mesh_lib.from_glb(_coloured(glb, edge))
        own = voxel_lib.keys(np.load(outputs / "coords.npy")[:, 1:])
        found = _cells(surface["verts"], surface["faces"])
        surface["verts"], centre, factor = _normalised(surface["verts"])
        keys = _cells(surface["verts"], surface["faces"])
        cells = voxel_lib.unpack(keys)
        np.save(folder / "coords_processed.npy", np.pad(cells, ((0, 0), (1, 0))).astype(np.int32))
        mesh_lib.save(folder, **surface)
        path = outputs / "cameras.npz"
        cameras = np.load(path) if path.is_file() else None
        return {
            **_pose(cameras, centre, factor),
            "downsample_factor": 1.0,
            "refined": result["refined"],
            "pose_source": "first used view, ReconViaGen's camera" if cameras else "none",
            "normalisation": {"centre": centre.tolist(), "factor": factor},
            "own_iou": voxel_lib.compare(found, own)["iou"],
            "cells": int(len(keys)),
            "seconds": result["seconds"],
            "peak_reserved_gb": result["peak_reserved_gb"],
            "gpu": result["gpu"],
        }

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options["sequence"])
        code = Path(options["code"]).resolve()
        shown = options["input"]
        if shown not in INPUTS:
            raise ConfigError(f"input {shown!r} is not one of {INPUTS}")

        frames = self._frames(cfg, subset, sequence)
        if not frames:
            raise ConfigError(f"no frames for sequence {sequence!r} in subset {subset!r}")
        picked = _picked(frames, options.get("views"), "even", None)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        work = (self.output_dir(cfg) / run_id / sequence).resolve()
        print(f"{sequence}: {len(picked)} of {len(frames)} frames used, run {run_id}")

        # input frames and ReconViaGen's settings
        self._write_input(picked, work / "input" / "images", shown)
        outputs = work / "reconviagen"
        outputs.mkdir(parents=True, exist_ok=True)
        (outputs / "settings.json").write_text(json.dumps(dict(options["app"]), indent=2))
        tool = Path(__file__).resolve().parents[2] / "tools" / "reconviagen_run.py"
        env = Path(options["env"]).resolve()
        command = [env / "bin" / "python", "-u", tool, "--code", code]
        command += ["--images", work / "input" / "images", "--out", outputs]
        command += ["--settings", outputs / "settings.json"]
        path = f"{env / 'bin'}{os.pathsep}{os.environ['PATH']}"
        _call(command, code, {**os.environ, "PATH": path, "CUDA_HOME": str(env)})

        pose = self._object(outputs, work / "object", options["color_edge"] * CELL)
        payload = {
            "sequence": sequence,
            "results": [
                {
                    "method": self.name,
                    "views": options.get("views"),
                    "selection": "even",
                    "input": shown,
                    "frames": [name for name, _ in frames],
                    "fused": [name for name, _ in picked],
                    "outputs": str(outputs.relative_to(work)),
                    **pose,
                }
            ],
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {"sequence": sequence, "run_id": run_id, "fused": len(picked)}

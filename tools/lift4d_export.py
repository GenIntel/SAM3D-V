"""
Export a finished Lift4D run: its canonical Gaussians as the object, every frame's deformed state.

Lift4D's own trainer state is rebuilt as its appearance stage built it (train_lift4d_scgs.GUI with
the stage's flags, the same smoothed SAM3D transforms) and its final checkpoint loaded; nothing is
trained. Written under <out>:

    object.npz        a vertex coloured mesh fused from depth and colour renders of the canonical
                      Gaussians and the cells its surface passes through, in SAM3D's frame 0
                      object box, scaled into the unit cube if outside
    check.npz         the same conversion applied to SAM3D's own frame 0 Gaussians and its mesh
    frames/<i>.ply    every frame's deformed Gaussians after its compose transform, in that frame's
                      SAM3D object box, as 3DGS ply
    frames.npz        every frame's cells and the canonical mesh carried by the deformation
    transforms.json   every frame's smoothed SAM3D object to camera transform, compose transform,
                      the render focal, the image size
    export.json       counts and checks

Runs in the lift4d env with the working directory at Lift4D's lift4d_scgs folder.

    cd <clone>/lift4d_scgs; python -u <repo>/tools/lift4d_export.py --frames <input> \
        --sam3d <stage 1 folder> --model <..._node_delta> --out <dir> --settings <json>
"""

import argparse
import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.getcwd())

import open3d as o3d  # noqa: E402
import train_lift4d_scgs as lift  # noqa: E402
from arguments import ModelParams, OptimizationParams  # noqa: E402
from plyfile import PlyData, PlyElement  # noqa: E402
from pytorch3d.ops import knn_points  # noqa: E402
from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply  # noqa: E402

# grid the cells index, over the unit cube
GRID = 64
# largest coordinate the cube holds
HALF = 0.5 - 1e-6
# SH degree 0 colour constant
SH_C0 = 0.28209479177387814


# the appearance stage's trainer, its final checkpoint loaded
def _trainer(frames, sam3d, model, settings):
    parser = ArgumentParser()
    lp, op = ModelParams(parser), OptimizationParams(parser)
    args = parser.parse_args([])
    for key, value in settings["stage"].items():
        setattr(args, key, value)
    args.model_path, args.deform_type = str(model), "node_delta"
    args.sam3d_data = lift.SAM3DDataLoader(
        selector="export",
        canonical_frame_idx=0,
        device="cuda",
        input_dir=str(sam3d),
        frames_dir=str(frames / "frames"),
        masks_dir=str(frames / "masks"),
        mask_name=settings["mask_name"],
    )
    gui = lift.GUI(args=args, dataset=lp.extract(args), opt=op.extract(args))
    if not gui.load_lift4d_checkpoint(iteration=settings["iteration"]):
        raise SystemExit(f"no checkpoint {settings['iteration']} under {model}")
    return gui


# Gaussian colours from their DC coefficients
def _rgb(features_dc):
    return torch.clamp(features_dc.reshape(-1, 3) * SH_C0 + 0.5, 0.0, 1.0)


# cells holding a centre over the opacity threshold
def _centre_cells(xyz, opacity, threshold):
    kept = xyz[opacity.reshape(-1) > threshold]
    cells = np.floor((kept + 0.5) * GRID).astype(np.int64)
    cells = cells[np.all((cells >= 0) & (cells < GRID), axis=1)]
    return np.unique(cells, axis=0)


# cells a surface passes through, from dense samples and its vertices
def _surface_cells(verts, faces, samples):
    import trimesh

    surface = trimesh.Trimesh(verts, faces, process=False)
    points, _ = trimesh.sample.sample_surface(surface, samples, seed=0)
    points = np.concatenate([points, verts])
    cells = np.clip(np.floor((points + 0.5) * GRID).astype(np.int64), 0, GRID - 1)
    return np.unique(cells, axis=0)


# overlap of two cell sets
def _iou(a, b):
    a = {tuple(c) for c in np.asarray(a).tolist()}
    b = {tuple(c) for c in np.asarray(b).tolist()}
    return len(a & b) / max(len(a | b), 1)


# camera centres spread over a sphere about the cube's middle
def _eyes(count, distance):
    index = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * index / count)
    azimuth = np.pi * (1 + 5**0.5) * index
    unit = np.stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1
    )
    return unit * distance


# world to OpenCV camera rotation looking from eye at the origin
def _look(eye):
    forward = -eye / np.linalg.norm(eye)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward])


# depth and colour of Gaussians from one camera, Lift4D's rasteriser
def _render(loader, gaussians, turn, eye, size, focal):
    xyz, quats, scales, opacity, dc = gaussians
    rotation = torch.tensor(turn, dtype=torch.float32, device="cuda")
    centre = torch.tensor(eye, dtype=torch.float32, device="cuda")
    xyz_cam = (xyz - centre) @ rotation.T
    q_turn = matrix_to_quaternion(rotation)[None].expand(len(quats), -1)
    quats_cam = quaternion_multiply(q_turn, quats)
    rgb, alpha, depth = loader.render_gaussian(
        xyz_cam, quats_cam, scales, opacity, dc, size, size, return_depth=True, focal_length=focal
    )
    alpha = alpha[..., 0]
    seen = alpha > 0.5
    depth = torch.where(seen, depth[..., 0] / alpha.clamp_min(1e-6), torch.zeros_like(alpha))
    colour = (rgb / 255.0) / alpha.clamp_min(1e-6)[..., None]
    return depth.cpu().numpy(), np.clip(colour.cpu().numpy(), 0, 1)


# a vertex coloured mesh fused from depth and colour renders over a sphere
def _fused(loader, gaussians, options):
    size, distance = options["size"], options["distance"]
    focal = size / (2 * np.tan(np.radians(options["fov"]) / 2))
    intrinsic = o3d.camera.PinholeCameraIntrinsic(size, size, focal, focal, size / 2, size / 2)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=options["voxel"],
        sdf_trunc=options["voxel"] * options["trunc_voxels"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for eye in _eyes(options["views"], distance):
        turn = _look(eye)
        depth, colour = _render(loader, gaussians, turn, eye, size, focal)
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray((colour * 255).astype(np.uint8))),
            o3d.geometry.Image(np.ascontiguousarray(depth.astype(np.float32))),
            depth_scale=1.0,
            depth_trunc=2 * distance,
            convert_rgb_to_intensity=False,
        )
        extrinsic = np.eye(4)
        extrinsic[:3, :3], extrinsic[:3, 3] = turn, -turn @ eye
        volume.integrate(image, intrinsic, extrinsic)
    mesh = volume.extract_triangle_mesh()
    return (
        np.asarray(mesh.vertices, np.float64),
        np.asarray(mesh.triangles, np.int64),
        np.asarray(mesh.vertex_colors, np.float64),
    )


# points and Gaussians scaled about the middle into the cube when they leave it
def _into_cube(*clouds):
    reach = max(float(np.abs(c).max()) for c in clouds if len(c))
    factor = reach / HALF if reach > HALF else 1.0
    return [c / factor for c in clouds], factor


# pixels of cell centres seen by the camera, the record's pose convention
def _projected(cells, pose, factor, focal, size):
    from pytorch3d.transforms import quaternion_to_matrix

    centres = ((np.asarray(cells, np.float64) + 0.5) / GRID - 0.5) * factor
    turn = quaternion_to_matrix(torch.tensor(pose["rotation"], dtype=torch.float64)).numpy()
    scale = np.asarray(pose["scale"], np.float64).reshape(-1)
    camera = (centres * scale) @ turn + np.asarray(pose["translation"]).reshape(-1)
    # x left, y up to pixels, the principal point in the middle
    u = -focal * camera[:, 0] / camera[:, 2] + size[1] / 2
    v = -focal * camera[:, 1] / camera[:, 2] + size[0] / 2
    return np.stack([v, u], axis=1).astype(np.int64)


# the method's own render of a frame's Gaussians and its overlap with the mask and the cells
def _frame_check(loader, gaussians, index, cells, pose, factor):
    xyz, quats, scales, opacity, dc = gaussians
    placed = loader.apply_transform_to_gaussian(xyz, quats, scales, loader.get_transform(index))
    height, width = loader.gt_image_sizes[index]
    _, alpha = loader.render_gaussian(*placed, opacity, dc, width, height)
    seen = alpha[..., 0] > 0.5
    mask = loader.get_mask(index) > 0.5
    pixels = _projected(cells, pose, factor, loader.focal_length, (height, width))
    inside = (pixels >= 0).all(axis=1) & (pixels[:, 0] < height) & (pixels[:, 1] < width)
    hits = seen.cpu().numpy()[tuple(pixels[inside].T)]
    return {
        "render_mask_iou": float((seen & mask).sum() / (seen | mask).sum().clamp_min(1)),
        "cells_in_render": float(hits.sum() / max(len(pixels), 1)),
    }


# symmetric surface distances in cells between two vertex sets
def _distances(a, b):
    ta = torch.tensor(a, dtype=torch.float32, device="cuda")[None]
    tb = torch.tensor(b, dtype=torch.float32, device="cuda")[None]
    ab = knn_points(ta, tb, K=1).dists[0, :, 0].sqrt().cpu().numpy() * GRID
    ba = knn_points(tb, ta, K=1).dists[0, :, 0].sqrt().cpu().numpy() * GRID
    return {
        "chamfer_cells": float((ab.mean() + ba.mean()) / 2),
        "f1_cell": float(2 / (1 / max((ab < 1).mean(), 1e-9) + 1 / max((ba < 1).mean(), 1e-9))),
    }


# 3DGS ply of one Gaussian set
def _write_ply(path, xyz, quats, scales, opacity, dc):
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    logit = np.log(np.clip(opacity, 1e-6, 1 - 1e-6) / (1 - np.clip(opacity, 1e-6, 1 - 1e-6)))
    columns = [xyz, np.zeros_like(xyz), dc.reshape(-1, 3), logit.reshape(-1, 1)]
    columns += [np.log(np.clip(scales, 1e-12, None)), quats]
    values = np.concatenate(columns, axis=1).astype(np.float32)
    elements = np.empty(len(values), dtype=[(n, "f4") for n in names])
    elements[:] = list(map(tuple, values))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


# vertices moved with their nearest Gaussians' displacement, inverse distance weighted
def _carried(verts, source, target, k):
    query = torch.tensor(verts, dtype=torch.float32, device="cuda")[None]
    found = knn_points(query, source[None], K=k)
    weights = 1.0 / (found.dists[0].sqrt() + 1e-6)
    weights = weights / weights.sum(dim=1, keepdim=True)
    shift = (target - source)[found.idx[0]]
    return (query[0] + (weights[..., None] * shift).sum(dim=1)).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--sam3d", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    start = time.time()
    (args.out / "frames").mkdir(parents=True, exist_ok=True)

    # the trainer reads the checkpoint folder of a model path of its own
    model = args.out / f"{args.model.name}"
    model.mkdir(exist_ok=True)
    link = model / "deform_gs"
    if not link.exists():
        link.symlink_to(args.model.resolve() / "deform_gs")
    torch.manual_seed(0)
    gui = _trainer(args.frames, args.sam3d, model, settings)
    loader, gs = gui.sam3d_data, gui.gaussians
    fuse, threshold, samples = settings["fuse"], settings["opacity"], settings["samples"]

    with torch.no_grad():
        canonical = (
            gs.get_xyz.detach(),
            gs.get_rotation.detach(),
            gs.get_scaling.detach(),
            gs.get_opacity.detach(),
            gs._features_dc.detach().permute(0, 2, 1),
        )
        xyz = canonical[0].cpu().numpy()
        opacity = canonical[3].cpu().numpy()

        # the object: cells and fused mesh of the canonical Gaussians
        verts, faces, colors = _fused(loader, canonical, fuse)
        (xyz_cube, verts_cube), factor = _into_cube(xyz, verts)
        cells = _surface_cells(verts_cube, faces, samples)
        centres = _centre_cells(xyz_cube, opacity, threshold)
        np.savez_compressed(
            args.out / "object.npz",
            cells=cells,
            verts=verts_cube,
            faces=faces,
            colors=colors,
            factor=factor,
        )
        _write_ply(
            args.out / "canonical.ply",
            xyz,
            *(c.cpu().numpy() for c in canonical[1:4]),
            canonical[4].reshape(-1, 3).cpu().numpy(),
        )

        # the same conversion on SAM3D's own frame 0 output against its own mesh
        first = loader.load_frame(loader.canonical_frame_idx, use_cache=False)
        sam3d = (
            first["xyz"],
            first["rotation"],
            first["scaling"],
            first["opacity"],
            first["features_dc"].reshape(-1, 1, 3),
        )
        own_verts, own_faces, own_colors = _fused(loader, sam3d, fuse)
        import trimesh

        glb = trimesh.load(Path(loader.frame_data[0]["frame_dir"]) / "result.glb", force="mesh")
        y_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        decoder = np.asarray(glb.vertices, np.float64) @ y_up.T
        decoder_colors = np.asarray(glb.visual.vertex_colors)[:, :3] / 255.0
        nearest = knn_points(
            torch.tensor(own_verts, dtype=torch.float32, device="cuda")[None],
            torch.tensor(decoder, dtype=torch.float32, device="cuda")[None],
            K=1,
        ).idx[0, :, 0]
        np.savez_compressed(
            args.out / "check.npz",
            verts=own_verts,
            faces=own_faces,
            colors=own_colors,
            decoder=decoder,
        )
        check = {
            "sam3d_gaussians": int(len(first["xyz"])),
            "fused_vs_decoder": _distances(own_verts, decoder),
            "fused_vs_decoder_colour_mae": float(
                np.abs(own_colors - decoder_colors[nearest.cpu().numpy()]).mean()
            ),
            "fused_vs_decoder_cells_iou": _iou(
                _surface_cells(own_verts, own_faces, samples),
                _surface_cells(decoder, np.asarray(glb.faces), samples),
            ),
        }

        # every frame's deformed Gaussians, its cells and the carried mesh, and its transforms
        frames, transforms, frame_cells, frame_verts = loader.get_frame_indices(), [], [], []
        size = list(loader.gt_image_sizes[frames[0]])
        source = canonical[0]
        frame0_shift = None
        for index in frames:
            deformed = gui._deform_at_frame(index)
            moved, scales = gui.apply_compose_transform_app(deformed, index, canonical[2])
            if index == frames[0]:
                frame0_shift = float((deformed - source).norm(dim=1).mean()) * GRID
            moved_np = moved.cpu().numpy()
            _write_ply(
                args.out / "frames" / f"{index:04d}.ply",
                moved_np,
                canonical[1].cpu().numpy(),
                scales.cpu().numpy(),
                opacity,
                canonical[4].reshape(-1, 3).cpu().numpy(),
            )
            carried = _carried(verts, source, moved, settings["carry_neighbours"])
            (moved_cube, carried_cube), frame_factor = _into_cube(moved_np, carried)
            frame_cells.append(_surface_cells(carried_cube, faces, samples))
            frame_verts.append(carried_cube)
            pose = loader.get_transform(index)
            slot = gui._compose_app_idx[index]
            entry = {
                "index": int(index),
                "rotation": pose["rotation"].reshape(-1).tolist(),
                "translation": pose["translation"].reshape(-1).tolist(),
                "scale": pose["scale"].reshape(-1).tolist(),
                "compose_scale": float(gui.compose_app_scale[slot]),
                "compose_rotation": gui.compose_app_rotation[slot].tolist(),
                "compose_translation": gui.compose_app_translation[slot].tolist(),
                "cube_factor": frame_factor,
            }
            placed = (moved, canonical[1], scales, canonical[3], canonical[4])
            entry.update(_frame_check(loader, placed, index, frame_cells[-1], entry, frame_factor))
            transforms.append(entry)
        np.savez_compressed(
            args.out / "frames.npz",
            cells=np.array(frame_cells, dtype=object),
            verts=np.array(frame_verts, dtype=object),
            faces=faces,
            colors=colors,
        )
        (args.out / "transforms.json").write_text(
            json.dumps(
                {"focal": float(loader.focal_length), "image_size": size, "frames": transforms},
                indent=1,
            )
        )

    summary = {
        "gaussians": int(len(xyz)),
        "cells": int(len(cells)),
        "mesh_vertices": int(len(verts)),
        "cube_factor": factor,
        "frame0_mean_shift_cells": frame0_shift,
        "centre_cells": int(len(centres)),
        "centre_vs_surface_cells_iou": _iou(centres, cells),
        "check": check,
        "render_mask_iou": float(np.mean([t["render_mask_iou"] for t in transforms])),
        "cells_in_render": float(np.mean([t["cells_in_render"] for t in transforms])),
        "seconds": time.time() - start,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
    }
    (args.out / "export.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

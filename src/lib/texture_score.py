"""
Scores the texture of a mesh: PSNR and LPIPS of two renders, compared where both show surface.

A mesh is rendered with its vertex colours and no lighting, so only the texture is compared. Two
uses: consecutive frames of one method rendered from the same fixed cameras around the canonical
grid, and a placed mesh rendered into a dataset camera against that frame's photo inside the mask.

    from lib.texture_score import canonical_views, compare, render_views, view_camera
    images = render_views(mesh, canonical_views())
    (image, covered), = render_views(mesh, [view_camera(camera, size)])
    psnr, lpips = compare(image, covered, photo, mask)
"""

import os

import numpy as np

from lib.co3d import camera_center, intrinsics_pixels

# headless rendering
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# render side, pixels
SIZE = 256
# canonical views: azimuths around the grid, their elevation in degrees, plus top and bottom
AZIMUTHS, ELEVATION = 8, 30.0
# canonical camera field of view, degrees, and distance, unit grid half diagonal over the half view
FOV = 40.0
DISTANCE = np.sqrt(3) / 2 / np.sin(np.radians(FOV / 2))
# fewest shared pixels a comparison needs
MIN_PIXELS = 64
# smallest colour error an 8-bit render can show, one step
COLOUR_STEP = 1 / 255
# smallest LPIPS crop side, pixels
MIN_CROP = 64
# smallest side the LPIPS network takes, pixels
NETWORK_SIDE = 31
# pyrender looks down its -z with y up, the dataset cameras down +z with x left
_TO_GL = np.diag([-1.0, 1.0, -1.0])
# one renderer and one LPIPS network per process
_STATE = {}


# the process's renderer for one image size
def _renderer(size):
    import pyrender

    if _STATE.get("size") != size:
        if "renderer" in _STATE:
            _STATE["renderer"].delete()
        _STATE["renderer"] = pyrender.OffscreenRenderer(size[1], size[0])
        _STATE["size"] = size
    return _STATE["renderer"]


# the process's LPIPS network, on the GPU when there is one
def _lpips():
    if "lpips" not in _STATE:
        import lpips
        import torch

        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _STATE["lpips"] = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        _STATE["device"] = device
    return _STATE["lpips"]


# unlit renders of vertex colours from several cameras, images in [0, 1] and covered pixels
def render_views(mesh, views):
    import pyrender
    import trimesh

    verts, faces, colors = mesh
    colored = trimesh.Trimesh(
        verts, faces, vertex_colors=np.round(colors * 255).astype(np.uint8), process=False
    )
    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[1.0, 1.0, 1.0])
    scene.add(pyrender.Mesh.from_trimesh(colored, smooth=False))
    rendered = []
    for pose, intrinsics, size in views:
        fx, fy, cx, cy = intrinsics
        camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=0.01, zfar=100.0)
        node = scene.add(camera, pose=pose)
        color, depth = _renderer(size).render(scene, flags=pyrender.RenderFlags.FLAT)
        scene.remove_node(node)
        rendered.append((color[..., :3].astype(np.float64) / 255.0, depth > 0))
    return rendered


# a dataset camera as a render pose and pixel intrinsics at the render size
def view_camera(camera, image_size):
    scale = SIZE / max(image_size)
    size = (round(image_size[0] * scale), round(image_size[1] * scale))
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(camera["R"], np.float64) @ _TO_GL
    pose[:3, 3] = camera_center(camera)
    return pose, intrinsics_pixels(camera, size), size


# fixed cameras around the canonical grid, looking at its middle
def canonical_views():
    focal = SIZE / 2 / np.tan(np.radians(FOV / 2))
    intrinsics, size = (focal, focal, SIZE / 2, SIZE / 2), (SIZE, SIZE)
    elevation = np.radians(ELEVATION)
    directions = [
        (np.cos(elevation) * np.cos(a), np.cos(elevation) * np.sin(a), np.sin(elevation))
        for a in np.linspace(0, 2 * np.pi, AZIMUTHS, endpoint=False)
    ]
    directions += [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    views = []
    for direction in directions:
        back = np.asarray(direction)
        up = np.array([0.0, 1.0, 0.0]) if abs(back[2]) > 0.99 else np.array([0.0, 0.0, 1.0])
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, np.cross(back, right), back], axis=1)
        pose[:3, 3] = DISTANCE * back
        views.append((pose, intrinsics, size))
    return views


# PSNR and LPIPS of two images where both show surface
def compare(image, covered, other, other_covered):
    import torch

    both = covered & other_covered
    if both.sum() < MIN_PIXELS:
        return np.nan, np.nan
    mse = float(((image - other) ** 2)[both].mean())
    psnr = 10 * np.log10(1.0 / max(mse, COLOUR_STEP**2))
    rows, cols = np.nonzero(both)
    top, left = rows.min(), cols.min()
    bottom = max(rows.max() + 1, min(top + MIN_CROP, both.shape[0]))
    right = max(cols.max() + 1, min(left + MIN_CROP, both.shape[1]))
    # a crop the border cut too small grows back
    if bottom - top < NETWORK_SIDE:
        top = max(bottom - MIN_CROP, 0)
    if right - left < NETWORK_SIDE:
        left = max(right - MIN_CROP, 0)
    crops = []
    for picture in (image, other):
        shown = np.where(both[..., None], picture, 0.0)[top:bottom, left:right]
        crops.append(torch.from_numpy(shown).permute(2, 0, 1)[None].float() * 2 - 1)
    network = _lpips()
    with torch.no_grad():
        distance = float(network(*[crop.to(_STATE["device"]) for crop in crops]).item())
    return psnr, distance

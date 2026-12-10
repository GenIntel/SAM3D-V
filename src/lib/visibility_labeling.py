"""
Visibility Labeling Task's required math functions.

    from lib import visibility_labeling as vis
    start, matches, inliers = vis.match_pose(model, rgb, frame, mesh, views, 0.99, 10**5, rng)
    pose, steps = vis.fit(unit, start, vis.thin(frame.seen, side), iterations, tolerance)
    first, hits = vis.raycast(frame, occupancy, pose)
    first, hits, carved = vis.raycast(frame, occupancy, pose, margin=noise.half_distance())
    image = vis.labels_on_frame(rgb, frame, labels, first)
    tokens, token_labels = vis.label_tokens(cells, vis.label_cells(frame, cells, first))
"""

import os
from functools import cache

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.stats import norm

from lib.co3d import camera_center, depth_scale, intrinsics_pixels, sample
from lib.voxel import GRID, TOKENS

# cell and token classes
UNKNOWN, SEEN, NOT_SEEN = 0, 1, 2
# token classes from their cells
PURE_SEEN, MIXED, PURE_HIDDEN = 0, 1, 2
# class colours by class index: unknown grey, seen green, not seen red
CLASS_COLORS = np.array([[0.75, 0.75, 0.75], [0.1, 0.65, 0.1], [0.85, 0.1, 0.1]])
# share of the class colour over the frame
TINT = 0.5
# DINOv2 input side and patch, in pixels
SIDE, PATCH = 448, 14
# ImageNet mean and deviation
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
# torch hub folder of DINOv2
HUB_REPO = "facebookresearch_dinov2_main"
# RANSAC draws per batch
BATCH = 1000


class Frame:
    """One frame's masked pointmap, its eroded core, border band and scale into CO3D."""

    def __init__(self, pointmap, mask, depth, camera, intrinsics, border):
        self.xyz = np.asarray(pointmap, np.float64)
        self.grid = self.xyz.shape[:2]
        # object pixels, above half probability
        self.obj = sample(mask, self.grid) > 127
        valid = self.obj & np.isfinite(self.xyz).all(axis=2) & (self.xyz[:, :, 2] > 0)
        self.core = binary_erosion(self.obj, iterations=border) & valid
        self.band = self.obj & ~self.core
        self.seen = self.xyz[self.core]
        self.camera = camera
        # no scale into the dataset without its depth
        self.scale = (
            np.nan
            if depth is None
            else depth_scale(self.xyz, valid, sample(np.asarray(depth, np.float64), self.grid))
        )
        k = np.asarray(intrinsics, np.float64)
        height, width = self.grid
        # normalised intrinsics into pointmap pixels
        self.fx, self.fy, self.cx, self.cy = (
            k[0, 0] * width,
            k[1, 1] * height,
            k[0, 2] * width,
            k[1, 2] * height,
        )

    @classmethod
    def from_depth(cls, depth, mask, camera, size, border, stride=1):
        """A frame whose surface is an exact depth map, already in the camera's own units.

        The pointmap is unprojected from the depth itself, so the scale against that same depth is
        one and the surface needs no reference to put it into the dataset's units.
        """
        depth = np.asarray(depth, np.float64)[::stride, ::stride]
        fx, fy, cx, cy = (v / stride for v in intrinsics_pixels(camera, size))
        rows, cols = np.indices(depth.shape, dtype=np.float64)
        xyz = np.stack([(cx - cols) * depth / fx, (cy - rows) * depth / fy, depth], axis=2)
        xyz[depth <= 0] = np.nan
        height, width = depth.shape
        normalised = np.array([[fx / width, 0.0, cx / width], [0.0, fy / height, cy / height]])
        return cls(xyz, mask, depth, camera, normalised, border)

    # camera points to pixel rows, columns and depth
    def project(self, points):
        z = points[:, 2]
        return self.cy - self.fy * points[:, 1] / z, self.cx - self.fx * points[:, 0] / z, z

    # integer pixels and which land in the grid
    def pixels(self, points):
        rows, cols, z = self.project(points)
        r, c = np.floor(rows).astype(int), np.floor(cols).astype(int)
        inside = (z > 0) & (r >= 0) & (r < self.grid[0]) & (c >= 0) & (c < self.grid[1])
        return r, c, z, inside

    # direction of each pixel ray, depth one
    def rays(self, rows, cols):
        return np.stack(
            [(self.cx - cols) / self.fx, (self.cy - rows) / self.fy, np.ones(len(rows))], 1
        )

    # camera points into the CO3D world
    def to_world(self, points):
        R = np.asarray(self.camera["R"], np.float64)
        return (points * self.scale) @ R.T + camera_center(self.camera)

    # CO3D world points into the camera
    def from_world(self, points):
        R = np.asarray(self.camera["R"], np.float64)
        return ((points - camera_center(self.camera)) @ R) / self.scale


# cells into the camera, p_cam = (p_local * s) @ M + t
def place(unit, pose):
    M, t, s = pose
    return (unit * s) @ M + t


# rotation angle of a matrix, in degrees
def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# median plus k MAD, the largest value noise reaches
def noise_bound(values):
    med = np.median(values)
    # largest noise of the values, in MAD
    k = np.sqrt(2 * np.log(len(values))) / norm.ppf(0.75)
    return float(med + k * np.median(np.abs(values - med)))


# histogram mode, the same surface peak
def _peak(values, bin_cells, reach):
    edges = np.arange(-reach, reach + bin_cells, bin_cells)
    hist, _ = np.histogram(values, edges)
    return float(edges[np.argmax(hist)] + bin_cells / 2)


def signed_distance(frame, cell, points_world, bin_cells, reach):
    """Signed distance in cells of world points to a frame's surface, behind positive."""
    cam = frame.from_world(points_world)
    r, c, z, inside = frame.pixels(cam)
    inside[inside] = frame.core[r[inside], c[inside]]
    residual = (z[inside] - frame.xyz[r[inside], c[inside], 2]) / cell
    # sign along the ray, magnitude in 3d
    distance = cKDTree(frame.seen).query(cam[inside], workers=-1)[0] / cell
    return np.where(residual >= _peak(residual, bin_cells, reach), distance, -distance)


def pool_distances(frames, cell_sizes, points_per_frame, bin_cells, reach, seed=0):
    """Every frame's points against every other frame's surface, pooled."""
    world = [f.to_world(f.seen) for f in frames]
    rng = np.random.default_rng(seed)
    pooled = []
    for i, frame in enumerate(frames):
        others = np.concatenate([w for j, w in enumerate(world) if j != i])
        pick = rng.choice(len(others), min(points_per_frame, len(others)), replace=False)
        pooled.append(signed_distance(frame, cell_sizes[i], others[pick], bin_cells, reach))
    return np.concatenate(pooled)


class NoiseModel:
    """P(same surface) by distance, the front side mirrored as noise."""

    def __init__(self, pooled, bin_cells, reach):
        self.bin = bin_cells
        self.edges = np.arange(0, reach + bin_cells, bin_cells)
        noise = np.histogram(-pooled[pooled < 0], self.edges)[0].astype(float)
        total = np.histogram(pooled[pooled >= 0], self.edges)[0].astype(float)
        excess = np.clip(total - noise, 0, None)
        self.curve = np.where(noise + excess > 0, noise / np.maximum(noise + excess, 1), 0.0)

    # probability of the same surface at each distance, in cells
    def p_same(self, distance):
        index = np.minimum(np.abs(distance) / self.bin, len(self.curve) - 1).astype(int)
        return self.curve[index]

    # distance where the probability first falls below a half
    def half_distance(self):
        below = np.nonzero(self.curve < 0.5)[0]
        return float(self.edges[below[0]]) if len(below) else float("nan")


class FixedNoise(NoiseModel):
    """P(same surface) from one tolerance, for a reference surface that is already exact.

    The pooled model reads the in front side of the frame to frame residual as its noise. On an
    exact surface the frames do not disagree, that side collapses into the first bin, and every
    fit scores about zero. A fixed Gaussian tolerance keeps the score meaningful instead.
    """

    def __init__(self, sigma_cells, bin_cells, reach):
        self.bin = bin_cells
        self.edges = np.arange(0, reach + bin_cells, bin_cells)
        centres = self.edges[:-1] + bin_cells / 2
        self.curve = np.exp(-0.5 * (centres / max(float(sigma_cells), 1e-9)) ** 2)


def umeyama(src, dst):
    """Scale, rotation and offset with dst close to scale * src @ R.T + offset."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(b.T @ a / len(a))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ flip @ vt
    scale = float(np.trace(np.diag(sv) @ flip) / ((a**2).sum() / len(a)))
    return scale, rotation, md - scale * ms @ rotation.T


# DINOv2 from the torch hub cache
@cache
def load_model(name):
    import torch

    repo = os.path.join(torch.hub.get_dir(), HUB_REPO)
    return torch.hub.load(repo, name, source="local").cuda().eval()


# patch features and centres of a square image
def patch_features(model, image):
    import torch
    from PIL import Image

    side = image.shape[0]
    resized = Image.fromarray((image * 255).astype(np.uint8)).resize((SIDE, SIDE))
    x = (np.asarray(resized, np.float64) / 255 - MEAN) / STD
    x = torch.as_tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32).cuda()
    with torch.no_grad():
        tokens = model.forward_features(x)["x_norm_patchtokens"][0]
    centre = (np.arange(SIDE // PATCH) + 0.5) * side / (SIDE // PATCH)
    rows, cols = np.meshgrid(centre, centre, indexing="ij")
    return torch.nn.functional.normalize(tokens, dim=1), rows.ravel(), cols.ravel()


# square box around a mask
def square_box(mask):
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = max(r1 - r0, c1 - c0)
    return (r0 + r1 - side) // 2, (c0 + c1 - side) // 2, side


# image inside a box, white outside
def crop(image, box):
    r, c, side = box
    out = np.ones((side, side, 3))
    r0, c0 = max(r, 0), max(c, 0)
    r1, c1 = min(r + side, image.shape[0]), min(c + side, image.shape[1])
    out[r0 - r : r1 - r, c0 - c : c1 - c] = image[r0:r1, c0:c1]
    return out


# patch centres back in image pixels
def _patch_pixels(rows, cols, box, shape):
    r = np.floor(rows + box[0]).astype(int)
    c = np.floor(cols + box[1]).astype(int)
    inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return np.clip(r, 0, shape[0] - 1), np.clip(c, 0, shape[1] - 1), inside


def photo_patches(model, rgb, frame):
    """Patch features of the masked photo and the pointmap point under each core patch."""
    height, width = rgb.shape[:2]
    # photo pixels to pointmap pixels
    rows = np.arange(height) * frame.grid[0] // height
    cols = np.arange(width) * frame.grid[1] // width
    obj = frame.obj[rows[:, None], cols[None, :]]
    box = square_box(obj)
    tokens, pr, pc = patch_features(model, crop(np.where(obj[..., None], rgb, 1.0), box))
    r, c, inside = _patch_pixels(pr, pc, box, (height, width))
    valid = inside & frame.core[rows[r], cols[c]]
    return tokens[valid], frame.xyz[rows[r[valid]], cols[c[valid]]]


def mesh_patches(model, mesh, views, fov):
    """Patch features of the mesh rendered from every view and the mesh point under each patch."""
    import torch
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        RasterizationSettings,
        look_at_rotation,
    )
    from pytorch3d.structures import Meshes

    device = torch.device("cuda")
    verts = torch.as_tensor(mesh["verts"], dtype=torch.float32, device=device)
    faces = torch.as_tensor(mesh["faces"], device=device)
    colors = torch.as_tensor(mesh["colors"], dtype=torch.float32, device=device)
    shape = Meshes([verts], [faces])
    rasterizer = MeshRasterizer(raster_settings=RasterizationSettings(image_size=SIDE))
    # bounding sphere fills the view
    distance = float(verts.norm(dim=1).max()) / np.sin(np.radians(fov) / 2)
    tokens, points = [], []
    for azimuth, elevation in views:
        a, e = np.radians(azimuth), np.radians(elevation)
        eye = distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        eye = torch.as_tensor(eye[None], dtype=torch.float32, device=device)
        # camera at the shape, z up
        R = look_at_rotation(eye, up=((0.0, 0.0, 1.0),), device=device)
        T = -torch.bmm(R.transpose(1, 2), eye[:, :, None])[:, :, 0]
        camera = FoVPerspectiveCameras(device=device, R=R, T=T, fov=fov)
        fragments = rasterizer(shape, cameras=camera)
        face = fragments.pix_to_face[0, :, :, 0]
        hit = (face >= 0).cpu().numpy()
        bary = fragments.bary_coords[0, :, :, 0, :, None]
        corners = faces[face.clamp(min=0)]
        point = (bary * verts[corners]).sum(2).cpu().numpy()
        color = (bary * colors[corners]).sum(2).cpu().numpy()
        box = square_box(hit)
        view_tokens, pr, pc = patch_features(model, crop(np.where(hit[..., None], color, 1.0), box))
        r, c, inside = _patch_pixels(pr, pc, box, hit.shape)
        keep = inside & hit[r, c]
        tokens.append(view_tokens[keep])
        points.append(point[r[keep], c[keep]])
    return torch.cat(tokens), np.concatenate(points)


# mutual nearest feature matches
def mutual_matches(a, b):
    similarity = a @ b.T
    forward = similarity.argmax(1).cpu().numpy()
    back = similarity.argmax(0).cpu().numpy()
    first = np.nonzero(back[forward] == np.arange(len(a)))[0]
    return first, forward[first]


# umeyama of many point samples
def _umeyama_batch(src, dst):
    ms, md = src.mean(1, keepdims=True), dst.mean(1, keepdims=True)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(np.einsum("bni,bnj->bij", b, a) / src.shape[1])
    sign = np.sign(np.linalg.det(u @ vt))
    flip = np.stack([np.ones_like(sign), np.ones_like(sign), sign], 1)
    rotation = u @ (flip[:, :, None] * vt)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (sv * flip).sum(1) / ((a**2).sum((1, 2)) / src.shape[1])
    offset = md[:, 0] - scale[:, None] * np.einsum("bj,bij->bi", ms[:, 0], rotation)
    return scale, rotation, offset


def ransac_similarity(src, dst, tolerance, confidence, max_draws, rng):
    """Similarity of the most matches within the tolerance, drawn until confident of one."""
    best = np.zeros(len(src), bool)
    draws, needed = 0, max_draws
    while draws < min(needed, max_draws):
        picks = np.stack([rng.choice(len(src), 3, replace=False) for _ in range(BATCH)])
        scale, rotation, offset = _umeyama_batch(src[picks], dst[picks])
        moved = scale[:, None, None] * np.einsum("nj,bij->bni", src, rotation) + offset[:, None]
        inliers = np.linalg.norm(moved - dst[None], axis=2) < tolerance
        inliers[~(np.isfinite(scale) & (scale > 0))] = False
        top = inliers.sum(1).argmax()
        if inliers[top].sum() > best.sum():
            best = inliers[top]
        draws += BATCH
        # draws needed at this share
        share = best.mean()
        if share > 0:
            needed = np.log(1 - confidence) / np.log(max(1 - share**3, np.finfo(float).tiny))
    scale, rotation, offset = umeyama(src[best], dst[best])
    return (rotation.T, offset, float(scale)), int(best.sum())


# spacing of neighbouring photo patches
def patch_footprint(points):
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def match_pose(model, rgb, frame, mesh, views, confidence, max_draws, rng):
    """Pose of the mesh, p_cam = (p_local * s) @ M + t, from matched photo and render features."""
    # camera's vertical field of view
    fov = float(np.degrees(2 * np.arctan(frame.grid[0] / 2 / frame.fy)))
    photo_tokens, photo_points = photo_patches(model, rgb, frame)
    mesh_tokens, mesh_points = mesh_patches(model, mesh, views, fov)
    i, j = mutual_matches(photo_tokens, mesh_tokens)
    tolerance = patch_footprint(photo_points)
    pose, inliers = ransac_similarity(
        mesh_points[j], photo_points[i], tolerance, confidence, max_draws, rng
    )
    return pose, len(i), inliers


# one point per cube of the given side
def thin(points, side):
    _, first = np.unique(np.floor(points / side).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(first)]


def fit(unit, pose, seen, iterations, tolerance):
    """Rigid plus scale ICP of the cells onto the frame's seen points."""
    M, t, s = (np.array(v, np.float64) for v in pose)
    for step in range(1, iterations + 1):
        cells = place(unit, (M, t, s))
        distance, nearest = cKDTree(cells).query(seen, workers=-1)
        keep = distance <= noise_bound(distance)
        c, R, b = umeyama(cells[nearest[keep]], seen[keep])
        M, t, s = M @ R.T, c * t @ R.T + b, s * c
        if (
            abs(c - 1) < tolerance
            and np.radians(angle(R)) < tolerance
            and np.linalg.norm(b) < tolerance
        ):
            break
    return (M, t, float(s)), step


def raycast(frame, occupancy, pose, margin=None):
    """First occupied cell along every pixel ray, its flat index or -1, and its entry point.

    With a margin, also the empty cells core rays cross ending at least margin cells before the hit.
    """
    M, t, s = pose
    rows, cols = np.mgrid[0 : frame.grid[0], 0 : frame.grid[1]]
    dirs = frame.rays(rows.ravel() + 0.5, cols.ravel() + 0.5)
    # camera and rays in cell units
    camera = (-t @ M.T / s + 0.5) * GRID
    heading = dirs @ M.T / s * GRID
    # cells per unit depth of every ray
    stretch = np.linalg.norm(heading, axis=1)
    # depths entering and leaving the grid
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = -camera / heading, (GRID - camera) / heading
    enter = np.maximum(np.minimum(low, high).max(1), 0)
    leave = np.maximum(low, high).min(1)
    # entry cell of every crossing ray
    ray = np.nonzero(enter < leave)[0]
    depth, heading = enter[ray], heading[ray]
    cell = np.clip(np.floor(camera + depth[:, None] * heading).astype(np.int64), 0, GRID - 1)
    sign = np.sign(heading).astype(np.int64)
    # depth to the next face, and per cell
    with np.errstate(divide="ignore", invalid="ignore"):
        face = np.where(sign != 0, (cell + (sign > 0) - camera) / heading, np.inf)
        across = np.abs(1 / heading)
    first = np.full(len(dirs), -1, np.int64)
    hits = np.full((len(dirs), 3), np.nan)
    hit_depth = np.full(len(dirs), np.nan)
    core = frame.core.ravel()
    crossed, keys, exits = [], [], []
    while len(ray):
        occupied = occupancy[tuple(cell.T)]
        found = ray[occupied]
        first[found] = np.ravel_multi_index(cell[occupied].T, (GRID,) * 3)
        hits[found] = depth[occupied, None] * dirs[found]
        hit_depth[found] = depth[occupied]
        # step across the nearest face
        axis = face.argmin(1)
        each = np.arange(len(ray))
        depth = face[each, axis]
        if margin is not None:
            # empty cells of core rays
            passing = ~occupied & core[ray]
            crossed.append(ray[passing])
            keys.append(np.ravel_multi_index(cell[passing].T, (GRID,) * 3))
            exits.append(depth[passing])
        cell[each, axis] += sign[each, axis]
        face[each, axis] += across[each, axis]
        going = ~occupied & ((cell >= 0) & (cell < GRID)).all(1)
        ray, depth, cell, sign, face, across = (
            v[going] for v in (ray, depth, cell, sign, face, across)
        )
    first, hits = first.reshape(frame.grid), hits.reshape(frame.grid + (3,))
    if margin is None:
        return first, hits
    # no ray crosses the grid
    if not crossed:
        return first, hits, np.empty(0, np.int64)
    crossed, keys, exits = np.concatenate(crossed), np.concatenate(keys), np.concatenate(exits)
    # crossed cells ending the margin before the hit
    gap = (hit_depth[crossed] - exits) * stretch[crossed]
    return first, hits, np.unique(keys[gap >= margin])


def label_cells(frame, cells, first):
    """Seen if first for a core pixel, unknown if only for a band pixel, else not seen."""
    flat = np.ravel_multi_index(cells.T, (GRID,) * 3)
    seen = np.isin(flat, first[frame.core & (first >= 0)])
    unknown = ~seen & np.isin(flat, first[frame.band & (first >= 0)])
    return np.where(seen, SEEN, np.where(unknown, UNKNOWN, NOT_SEEN)).astype(np.int8)


# tint frame by first hit
def labels_on_frame(rgb, frame, labels, first):
    flat = np.ravel_multi_index(labels["cells"].T, (GRID,) * 3)
    order = np.argsort(flat)
    hit = first >= 0
    classes = np.full(frame.grid, -1)
    classes[hit] = labels["cell_labels"][order[np.searchsorted(flat[order], first[hit])]]
    image = np.asarray(rgb, np.float64) / 255
    # pointmap grid up to the frame
    rows = np.arange(image.shape[0]) * frame.grid[0] // image.shape[0]
    cols = np.arange(image.shape[1]) * frame.grid[1] // image.shape[1]
    classes = classes[rows[:, None], cols[None, :]]
    tinted = classes >= 0
    image[tinted] = (1 - TINT) * image[tinted] + TINT * CLASS_COLORS[classes[tinted]]
    return image


def label_tokens(cells, cell_labels):
    """Token indices in raster order and their class from the cells they hold."""
    tokens, member = np.unique(
        np.ravel_multi_index((cells // (GRID // TOKENS)).T, (TOKENS,) * 3), return_inverse=True
    )
    seen = np.bincount(member, cell_labels == SEEN)
    unknown = np.bincount(member, cell_labels == UNKNOWN)
    labels = np.where(seen > 0, SEEN, np.where(unknown > 0, UNKNOWN, NOT_SEEN)).astype(np.int8)
    return tokens, labels


def token_counts(cells, cell_labels, side):
    """Seen and not seen cells of every token of a side^3 grid, raster order."""
    index = np.ravel_multi_index((cells // (GRID // side)).T, (side,) * 3)
    seen = np.bincount(index, cell_labels == SEEN, minlength=side**3)
    hidden = np.bincount(index, cell_labels == NOT_SEEN, minlength=side**3)
    return seen, hidden


def token_classes(seen, hidden):
    """Pure seen, mixed or pure hidden per token, -1 with only unknown cells."""
    out = np.full(len(seen), -1)
    out[(seen > 0) & (hidden == 0)] = PURE_SEEN
    out[(seen > 0) & (hidden > 0)] = MIXED
    out[(seen == 0) & (hidden > 0)] = PURE_HIDDEN
    return out


def soft_vsd(frame, first, hits, noise, cell):
    """Agreement of the shape's visible surface with the observed one, per pixel and overall."""
    rendered = first >= 0
    union = (frame.core | rendered) & ~frame.band
    both = frame.core & rendered
    per_pixel = np.zeros(frame.grid)
    per_pixel[both] = noise.p_same(cKDTree(frame.seen).query(hits[both], workers=-1)[0] / cell)
    size = max(union.sum(), 1)
    parts = {
        "both": both.sum() / size,
        "mask only": (frame.core & ~rendered).sum() / size,
        "shape only": (rendered & ~frame.core & ~frame.band).sum() / size,
    }
    return float(per_pixel[union].sum() / size), parts, per_pixel, union


def gate(scores):
    """Lowest VSD a frame keeps, the sequence median minus k MAD."""
    scores = np.asarray(scores, np.float64)
    med = np.median(scores)
    # largest noise of the scores, in MAD
    k = np.sqrt(2 * np.log(len(scores))) / norm.ppf(0.75)
    return float(med - k * np.median(np.abs(scores - med)))

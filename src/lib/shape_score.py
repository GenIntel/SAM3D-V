"""
Scores a voxel shape against a ground truth cloud per region, and measures how a shape changes.

A shape reaches the cloud by a fit: matched FPFH descriptors and RANSAC, refined by a two way ICP,
one per video in the reporters; cube starts and the same ICP, one per frame in the visibility truth
task. A frame's own pose, with the correction that takes
the frame's MoGe camera onto the true camera (from the same pixels against the true depth) and the
true camera, gives the object's centre and size in the world.

    from lib.shape_score import Truth, camera_fix, place, register_keys, score_shape, unit_shape
    truth = Truth(points, seen)  # seen: points to flags, all seen when none
    unit, samples = unit_shape(keys)
    placement = register_keys(keys, truth, median=False)
    score_shape(truth, place(unit, placement), place(samples, placement))["whole"]["f_2"]
    centre, size = world_pose(pose, camera_fix(frame, depth, camera, size), camera)
    iou, chamfer = grid_change(keys, previous_keys)
"""

import itertools

import numpy as np
from scipy.spatial import cKDTree

from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.co3d import camera_center, intrinsics_pixels, sample

# percentile of the cloud that sets the grid, each side
GRID_PERCENTILE = 1
# cloud point spacing, in cells
THIN_CELLS = 0.5
# distances counted as a match in F-score, in cells
TAUS = (1, 2)
# samples per axis inside a voxelised shape cell
CELL_SAMPLES = 3
# most ICP steps and when a step counts as settled
ALIGN_STEPS, ALIGN_TOLERANCE = 200, 1e-5
# points and steps of each coarse start
ALIGN_COARSE_POINTS, ALIGN_COARSE_STEPS = 3000, 30
# seed of the point subsets the coarse starts use
ALIGN_SEED = 0
# feature registration: thinning voxel in truth cells, normal and descriptor radius in voxels
REGISTER_VOXEL, NORMAL_RADIUS, FEATURE_RADIUS = 2.0, 2.0, 5.0
# feature registration: match distance in voxels, most draws and the confidence to stop at
MATCH_RADIUS, REGISTER_DRAWS, REGISTER_CONFIDENCE = 1.5, 100000, 0.999
# neighbours of a normal and of a descriptor
NORMAL_NEIGHBOURS, FEATURE_NEIGHBOURS = 30, 100
# edge length ratio a matched triple must keep
EDGE_RATIO = 0.9
# start scale ratio flagging clouds
CLOUD_RATIO = 1.5
# object pixels with a depth a camera fix needs, three fix a similarity
MIN_PAIRS = 3
# the regions a score is given on
REGIONS = ("seen", "hidden", "whole")
# the metrics of one region
METRICS = (
    "iou",
    "chamfer",
    *(f"{name}_{tau}" for tau in TAUS for name in ("precision", "recall", "f")),
)


# first point per cell
def _thin_index(points, side):
    _, first = np.unique(np.floor(points / side).astype(np.int64), axis=0, return_index=True)
    return np.sort(first)


class Truth:
    """The cloud with one grid, one cell size and a seen flag per point."""

    def __init__(self, points, seen=None):
        low = np.percentile(points, GRID_PERCENTILE, axis=0)
        high = np.percentile(points, 100 - GRID_PERCENTILE, axis=0)
        self.cell = float((high - low).max()) / voxel_lib.GRID
        self.origin = (low + high) / 2 - self.cell * voxel_lib.GRID / 2
        kept = _thin_index(points, self.cell * THIN_CELLS)
        self.points = points[kept]
        self.seen = (
            np.ones(len(kept), bool) if seen is None else np.asarray(seen(self.points), bool)
        )
        self.regions = REGIONS if not self.seen.all() else ("seen",)
        self.tree = cKDTree(self.points)
        self.anchor = self.points[self.seen]
        self.anchor_tree = cKDTree(self.anchor)
        self.voxels = {r: self.voxelise(self.points[self.mask(r)]) for r in self.regions}

    # region as point flags
    def mask(self, region):
        return {"seen": self.seen, "hidden": ~self.seen, "whole": np.ones_like(self.seen)}[region]

    # points into grid keys
    def voxelise(self, points):
        cells = np.floor((points - self.origin) / self.cell).astype(np.int64)
        inside = ((cells >= 0) & (cells < voxel_lib.GRID)).all(axis=1)
        return voxel_lib.keys(cells[inside])


# rotations of the cube
def cube_rotations():
    turns = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            turn = np.zeros((3, 3))
            turn[range(3), axes] = signs
            if np.linalg.det(turn) > 0:
                turns.append(turn)
    return turns


# right handed principal axes
def principal_axes(points):
    axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2].T
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    return axes


# one two way ICP step
def two_way_step(moved, cloud, tree):
    distance, nearest = tree.query(moved)
    keep = distance <= vis.noise_bound(distance)
    back, closest = cKDTree(moved).query(cloud)
    kept = back <= vis.noise_bound(back)
    source = np.concatenate([moved[keep], moved[closest[kept]]])
    target = np.concatenate([tree.data[nearest[keep]], cloud[kept]])
    return vis.umeyama(source, target)


# mean distance both ways
def two_way_distance(moved, cloud, tree):
    return tree.query(moved)[0].mean() + cKDTree(moved).query(cloud)[0].mean()


# ICP until settled
def refine(points, start, cloud, tree, steps):
    scale, turn, shift = start
    moved = scale * points @ turn + shift
    for _ in range(steps):
        c, R, b = two_way_step(moved, cloud, tree)
        if not (np.isfinite(c) and np.isfinite(R).all() and np.isfinite(b).all()):
            break
        moved = c * moved @ R.T + b
        scale, turn, shift = scale * c, turn @ R.T, c * shift @ R.T + b
        if (
            abs(c - 1) < ALIGN_TOLERANCE
            and np.radians(vis.angle(R)) < ALIGN_TOLERANCE
            and np.linalg.norm(b) < ALIGN_TOLERANCE
        ):
            break
    return scale, turn, shift


# coarse fit and two way distance per cube start
def coarse_starts(points, truth):
    rng = np.random.default_rng(ALIGN_SEED)
    few = points[rng.permutation(len(points))[:ALIGN_COARSE_POINTS]]
    cloud = truth.anchor[rng.permutation(len(truth.anchor))[:ALIGN_COARSE_POINTS]]
    middle, target = points.mean(axis=0), truth.anchor.mean(axis=0)
    size = np.sqrt(truth.anchor.var(axis=0).sum() / points.var(axis=0).sum())
    frame, goal = principal_axes(points), principal_axes(truth.anchor)
    starts = []
    for cube in cube_rotations():
        turn = frame @ cube @ goal.T
        start = (size, turn, target - size * middle @ turn)
        found = refine(few, start, cloud, truth.anchor_tree, ALIGN_COARSE_STEPS)
        moved = found[0] * few @ found[1] + found[2]
        starts.append((found, two_way_distance(moved, cloud, truth.anchor_tree)))
    return starts


# best start refined on every point
def fit_shape(points, truth, starts):
    best = starts[int(np.nanargmin([score for _, score in starts]))][0]
    return refine(points, best, truth.anchor, truth.anchor_tree, ALIGN_STEPS)


# MoGe's camera onto the true camera, from the frame's object pixels against the true depth,
# none when too few object pixels carry a depth
def camera_fix(frame, depth, camera, size):
    height, width = size
    fx, fy, cx, cy = intrinsics_pixels(camera, size)
    rows = ((np.arange(frame.grid[0]) + 0.5) * height / frame.grid[0]).astype(int)
    cols = ((np.arange(frame.grid[1]) + 0.5) * width / frame.grid[1]).astype(int)
    d = sample(np.asarray(depth, np.float64), frame.grid)
    true = np.stack([(cx - cols[None, :]) * d / fx, (cy - rows[:, None]) * d / fy, d], axis=2)
    pairs = frame.core & (d > 0)
    if pairs.sum() < MIN_PAIRS:
        return None
    s, R, t = vis.umeyama(frame.xyz[pairs], true[pairs])
    return lambda x: s * x @ R.T + t


# unit points to the world, by a pose, a camera fix and the true camera
def _world(pose, fix, camera):
    turn, centre = np.asarray(camera["R"], np.float64), camera_center(camera)
    return lambda x: fix(vis.place(x, pose)) @ turn.T + centre


# object centre and size in the world, by a pose, a camera fix and the true camera
def world_pose(pose, fix, camera):
    world = _world(pose, fix, camera)
    origin = world(np.zeros((1, 3)))[0]
    return origin, float(np.linalg.norm(world(np.eye(3)) - origin, axis=1).mean())


# unit points and their samples of packed cells
def unit_shape(keys):
    cells = voxel_lib.unpack(keys)
    return (cells + 0.5) / voxel_lib.GRID - 0.5, cell_samples(cells)


# points under one placement
def place(points, placement):
    scale, turn, shift = placement
    return scale * points @ turn + shift


# thinned points with their FPFH descriptors
def _features(points, voxel):
    import open3d as o3d

    search = o3d.geometry.KDTreeSearchParamHybrid
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(voxel)
    cloud.estimate_normals(search(radius=NORMAL_RADIUS * voxel, max_nn=NORMAL_NEIGHBOURS))
    features = o3d.pipelines.registration.compute_fpfh_feature(
        cloud, search(radius=FEATURE_RADIUS * voxel, max_nn=FEATURE_NEIGHBOURS)
    )
    return cloud, features


# the cloud's seen points with their descriptors, once per process and truth
_TARGETS = {}


def _target(truth):
    if id(truth) not in _TARGETS:
        _TARGETS.clear()
        _TARGETS[id(truth)] = _features(truth.anchor, REGISTER_VOXEL * truth.cell)
    return _TARGETS[id(truth)]


# median radius of points
def _radius(points):
    return float(np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)))


# spread and radius scales
def start_scales(unit, cloud):
    spread = np.sqrt(cloud.var(axis=0).sum() / unit.var(axis=0).sum())
    return spread, _radius(cloud) / _radius(unit)


# packed cells placed on the cloud by matched shape descriptors, refined two way
def register_keys(keys, truth, median):
    import open3d as o3d

    registration = o3d.pipelines.registration
    unit, _ = unit_shape(keys)
    size = start_scales(unit, truth.anchor)[1 if median else 0]
    voxel = REGISTER_VOXEL * truth.cell
    source, source_features = _features(size * unit, voxel)
    target, target_features = _target(truth)
    o3d.utility.random.seed(ALIGN_SEED)
    found = registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_features,
        target_features,
        True,
        MATCH_RADIUS * voxel,
        registration.TransformationEstimationPointToPoint(False),
        3,
        [
            registration.CorrespondenceCheckerBasedOnEdgeLength(EDGE_RATIO),
            registration.CorrespondenceCheckerBasedOnDistance(MATCH_RADIUS * voxel),
        ],
        registration.RANSACConvergenceCriteria(REGISTER_DRAWS, REGISTER_CONFIDENCE),
    )
    transform = np.asarray(found.transformation)
    start = (size, transform[:3, :3].T, transform[:3, 3])
    return refine(unit, start, truth.anchor, truth.anchor_tree, ALIGN_STEPS)


# F at the widest tau of cell centres on one region, a cheap ranking score
def quick_f(truth, points, region):
    tau = TAUS[-1]
    near = truth.tree.query(points)[0] / truth.cell
    far = cKDTree(points).query(truth.points[truth.mask(region)])[0] / truth.cell
    precision, recall = _mean(near <= tau), _mean(far <= tau)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


# cell IoU and Chamfer in cells between two frames' shapes, as they are
def grid_change(keys, previous):
    from lib.mesh import chamfer

    iou = voxel_lib.compare(keys, previous)["iou"]
    return iou, chamfer(voxel_lib.unpack(keys), voxel_lib.unpack(previous))


# samples inside each cell
def cell_samples(cells):
    steps = (np.arange(CELL_SAMPLES) + 0.5) / CELL_SAMPLES
    grid = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3)
    return ((cells[:, None] + grid).reshape(-1, 3)) / voxel_lib.GRID - 0.5


# mean, nan when empty
def _mean(values):
    return float(values.mean()) if len(values) else float("nan")


# metrics on one region
def _region_scores(truth, region, to_truth, to_shape, in_region, sample_keys):
    mask = truth.mask(region)
    near, far = to_truth[in_region], to_shape[mask]
    shared = np.intersect1d(sample_keys, truth.voxels[region]).size
    union = np.union1d(sample_keys, truth.voxels[region]).size
    row = {"iou": shared / max(union, 1), "chamfer": (_mean(near) + _mean(far)) / 2}
    for tau in TAUS:
        precision, recall = _mean(near <= tau), _mean(far <= tau)
        row[f"precision_{tau}"], row[f"recall_{tau}"] = precision, recall
        row[f"f_{tau}"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return row


# metrics per region
def score_shape(truth, points, samples, regions=None):
    to_truth, nearest = truth.tree.query(points)
    to_truth = to_truth / truth.cell
    to_shape = cKDTree(points).query(truth.points)[0] / truth.cell
    nearest_sample = truth.tree.query(samples)[1]
    scores = {}
    for region in regions or truth.regions:
        in_region = truth.mask(region)[nearest]
        keys = truth.voxelise(samples[truth.mask(region)[nearest_sample]])
        scores[region] = _region_scores(truth, region, to_truth, to_shape, in_region, keys)
    return scores

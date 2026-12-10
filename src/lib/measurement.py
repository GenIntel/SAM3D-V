"""
Measures one video's frames for every method row on shape, sculpt, flips, pose and texture, and
writes the per frame csv, the figure and the summary tables the measurement reporters share.

A row is one method's frames: record rows, rotations, packed cells and mesh folders, and for ours
the sculpt. Shape and texture are measured in worker processes, one placement per row and video:
the fits of every few frames, the one whose cell centres score the best median F@2 on every second
frame kept, nothing fitted per frame; on a cloud holding more than the object every row's fits start
from the median radius scale. Texture is scored on each frame's mesh cut to the row's cells
of that frame. A frame SAM3D halved over its voxel limit is measured back at full size: its
cells and mesh grown by its `downsample_factor`, its scale divided by it.

    from lib.measurement import Row, flip_kinds, measure, photo_views, tables, world_series
    views = photo_views(layout, metas, mask_type)
    series = measure({"sam3d": Row(frames, rotations, keys, meshes)}, truth, views, 4, 5, 12, False)
    series["sam3d"].update(world_series(frames, rotations, fixes, cameras, truth.cell))
    kinds, allowance = flip_kinds(rotations, [c["R"] for c in cameras], keys, [1, 2, 4, 8])
"""

import csv
import json
import multiprocessing
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from core import meta as meta_io
from lib import mesh as mesh_lib
from lib import shape_score as score
from lib import texture_score as texture
from lib import voxel as voxel_lib
from lib.flip import Flip
from lib.loaders import load_gray, load_image
from lib.plots import DPI, MUTED, Curve, draw_comparison
from lib.pose import to_matrix

# every n-th frame ranks a video's candidate placements
RANK_STEP = 2
# consecutive frames one worker renders, each frame's fixed views rendered once
TEXTURE_BLOCK = 8
# shown F-score tolerance, cells
TAU = 1
# accuracy metrics kept per region
METRICS = (
    "chamfer",
    "iou",
    *(f"{m}_{t}" for t in score.TAUS for m in ("f", "precision", "recall")),
)
# the flip kinds the offline detector labels a correction with
KINDS = ("pose", "pose and shape", "shape", "unknown")
# the canonical flip kinds, the shape turned in its grid
CANONICAL = ("pose and shape", "shape")
# texture series, between frames and against the photos
TEXTURE = ("tex_cons_psnr", "tex_cons_lpips", "tex_acc_psnr", "tex_acc_lpips")
# series against the frame before
CHANGES = (
    "cons_iou",
    "cons_chamfer",
    "tex_cons_psnr",
    "tex_cons_lpips",
    "rot_change",
    "trans_change",
    "scale_change",
)
# pose series, change between frames and drift from the video's mean
POSE = ("rot_change", "rot_drift", "trans_change", "trans_drift", "scale_change", "scale_drift")
# the sculpt series shown
SCULPT = (f"sculpt_precision_{TAU}", f"sculpt_recall_{TAU}", f"sculpt_f_{TAU}")
# parts of a video the sculpt table averages over
PARTS = 4
# the tables: title and (series, label, lower is better) per column, acc_ on the main region
TABLES = (
    (
        "Shape",
        (
            ("cons_iou", "Shape consistency, IoU", False),
            ("cons_chamfer", "Shape consistency, Chamfer (cells)", True),
            (f"acc_f_{TAU}", f"Shape accuracy, F@{TAU}", False),
            ("acc_chamfer", "Shape accuracy, Chamfer (cells)", True),
            ("flips_canonical", "Canonical flips (%)", True),
        ),
    ),
    (
        "Pose",
        (
            ("flips_pose", "Pose flips (%)", True),
            ("rot_change", "Pose consistency, rotation change (deg)", True),
            ("scale_drift", "Scale drift (%)", True),
        ),
    ),
    (
        "Texture",
        (
            ("tex_cons_psnr", "Texture consistency, PSNR", False),
            ("tex_cons_lpips", "Texture consistency, LPIPS", True),
            ("tex_acc_psnr", "Texture accuracy, PSNR", False),
            ("tex_acc_lpips", "Texture accuracy, LPIPS", True),
        ),
    ),
)
# how to read each kind of figure, for the header of its mosaic
GUIDE = {
    "shape": f"Shape accuracy F@{TAU}: higher is better.   Shape consistency IoU between frames: "
    "higher and flatter is steadier.   Dotted lines: canonical flips.",
    "sculpt": f"Our sculpt alone against SAM3D per frame. F@{TAU}, precision and recall: higher is "
    "better; ours rises as the sculpt grows while its precision stays high.",
    "pose": "Rotation, translation and scale drift from the video's mean: lower and flatter is "
    "steadier.   Dotted lines: pose flips.",
    "texture": "Texture consistency LPIPS between frames: lower is steadier.   Texture accuracy "
    "LPIPS against the photos: lower is closer.",
}
# objects side by side in a mosaic
MOSAIC_COLUMNS = 2
# header height of a mosaic, inches
MOSAIC_HEADER = 0.9
# the colour of SAM3D's and our line, the reference palette's first two categorical slots
COLORS = {"sam3d": "#eb6834", "ours": "#2a78d6"}
# shared state of the worker processes
_JOB = {}


@dataclass
class Row:
    """One method's frames of a video: record rows, rotations, packed cells, mesh folders with the
    turn their shape takes, and the sculpt when the row has one."""

    frames: list
    rotations: list
    keys: list
    meshes: list
    sculpt: list | None = None


# the region a video's accuracy is read on
def main_region(regions):
    return "whole" if "whole" in regions else "seen"


# a frame's SAM3D grid factor
def downsample(frame):
    return frame.get("downsample_factor") or 1


# halved and rejected frame counts
def halved(frames):
    found = [frame for frame in frames if downsample(frame) != 1]
    return len(found), sum(not frame.get("added", True) for frame in found)


# series from a frame on
def crop(series, start):
    if not start:
        return series
    kept = {key: list(values[start:]) for key, values in series.items()}
    for key in CHANGES:
        if key in kept and kept[key]:
            kept[key][0] = np.nan
    return kept


# mean, nan when nothing is finite
def nanmean(values):
    values = np.asarray(values, np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


# one row's frame fitted onto the cloud
def _fit(job):
    name, index = job
    return score.register_keys(_JOB["rows"][name].keys[index], _JOB["truth"], _JOB["median"])


# median ranking score of every few of a row's frames under one placement
def _median(job):
    name, placement = job
    values = []
    for keys in _JOB["rows"][name].keys[::RANK_STEP]:
        unit, _ = score.unit_shape(keys)
        values.append(score.quick_f(_JOB["truth"], score.place(unit, placement), _JOB["region"]))
    return float(np.nanmedian(values))


# scores of packed cells under a placement
def _scored(keys, placement):
    unit, samples = score.unit_shape(keys)
    return score.score_shape(
        _JOB["truth"], score.place(unit, placement), score.place(samples, placement)
    )


# one frame of a row under the row's placement, and the sculpt alone where the row has one
def _frame(job):
    name, index = job
    row, placement = _JOB["rows"][name], _JOB["placement"][name]
    scores = _scored(row.keys[index], placement)
    if row.sculpt is None:
        return scores, scores
    sculpt = row.sculpt[index]
    return scores, _scored(sculpt, placement) if len(sculpt) else None


# cell change between a row's frame and the one before
def _pair(job):
    name, index = job
    keys = _JOB["rows"][name].keys
    return score.grid_change(keys[index], keys[index - 1])


# one frame's mesh, restored, turned, cut
def _mesh(name, index):
    row = _JOB["rows"][name]
    folder, turn = row.meshes[index]
    if not (folder / mesh_lib.FILE).is_file():
        return None
    surface = mesh_lib.load(folder)
    verts, factor = surface["verts"], downsample(row.frames[index])
    if factor != 1:
        verts = voxel_lib.unshrink(
            verts, voxel_lib.keys(voxel_lib.load(folder, "processed")), factor
        )
    verts = verts if turn is None else verts @ turn
    return verts, voxel_lib.faces_near(verts, surface["faces"], row.keys[index]), surface["colors"]


# texture of a block of a row's frames: each against the frame before from fixed views, and
# against every photo
def _texture(job):
    name, start, stop = job
    views = texture.canonical_views()
    before = _mesh(name, start - 1) if start else None
    before = texture.render_views(before, views) if before is not None else None
    values = []
    for index in range(start, stop):
        mesh = _mesh(name, index)
        if mesh is None:
            values.append([np.nan] * len(TEXTURE))
            before = None
            continue
        current = texture.render_views(mesh, views)
        pairs = [texture.compare(*a, *b) for a, b in zip(current, before)] if before else []
        placed = (score.place(mesh[0], _JOB["placement"][name]), mesh[1], mesh[2])
        photos = texture.render_views(placed, [view for view, _ in _JOB["views"]])
        shots = [texture.compare(*a, *b) for a, (_, b) in zip(photos, _JOB["views"])]
        values.append([nanmean([p[k] for p in group]) for group in (pairs, shots) for k in (0, 1)])
        before = current
    return values


# every frame's camera and photo at the render size
def photo_views(layout, metas, mask_type):
    views = []
    for meta in metas:
        camera = texture.view_camera(meta["camera"], meta["size"])
        size = camera[2]
        photo = load_image(layout.resolve(meta_io.rpath(meta, "rgb")))
        photo = np.asarray(photo.resize((size[1], size[0]), Image.BOX), np.float64) / 255.0
        mask = load_gray(layout.resolve(meta_io.rpath(meta, "mask", mask_type)))
        mask = Image.fromarray(np.asarray(mask, np.uint8)).resize((size[1], size[0]), Image.NEAREST)
        views.append((camera, (photo, np.asarray(mask) > 127)))
    return views


# shape, sculpt and texture series of the rows, each placed once for the video
def measure(rows, truth, views, every, workers, fit_workers, median):
    _JOB.clear()
    region = main_region(truth.regions)
    _JOB.update(rows=rows, truth=truth, region=region, views=views, median=median)
    count = len(next(iter(rows.values())).keys)
    context = multiprocessing.get_context("fork")
    with context.Pool(fit_workers) as pool:
        jobs = [(name, index) for name in rows for index in range(0, count, every)]
        fits = pool.map(_fit, jobs)
        medians = pool.map(_median, [(name, fit) for (name, _), fit in zip(jobs, fits)])
    _JOB["placement"] = {}
    for name in rows:
        picks = [(m, f) for (n, _), f, m in zip(jobs, fits, medians) if n == name]
        _JOB["placement"][name] = max(picks, key=lambda pick: pick[0])[1]
    with context.Pool(workers) as pool:
        frames = [(name, index) for name in rows for index in range(count)]
        scored = dict(zip(frames, pool.map(_frame, frames)))
        pairs = [(name, index) for name in rows for index in range(1, count)]
        changes = dict(zip(pairs, pool.map(_pair, pairs)))
        blocks = [
            (name, start, min(start + TEXTURE_BLOCK, count))
            for name in rows
            for start in range(0, count, TEXTURE_BLOCK)
        ]
        textures = {}
        for (name, start, _), values in zip(blocks, pool.map(_texture, blocks)):
            for offset, value in enumerate(values):
                textures[(name, start + offset)] = value
    series = {}
    for name in rows:
        out = {}
        for index in range(count):
            scores, alone = scored[(name, index)]
            values = {f"acc_{r}_{m}": scores[r][m] for r in truth.regions for m in METRICS}
            values["cons_iou"], values["cons_chamfer"] = changes.get((name, index), (np.nan,) * 2)
            for tau in score.TAUS:
                precision = alone[region][f"precision_{tau}"] if alone else np.nan
                recall = alone["seen"][f"recall_{tau}"] if alone else np.nan
                total = precision + recall
                values[f"sculpt_precision_{tau}"] = precision
                values[f"sculpt_recall_{tau}"] = recall
                values[f"sculpt_f_{tau}"] = 2 * precision * recall / total if total else np.nan
            values.update(zip(TEXTURE, textures[(name, index)]))
            for key, value in values.items():
                out.setdefault(key, []).append(float(value))
        series[name] = out
    return series


# angle between two rotation matrices, degrees
def _angle(a, b):
    return float(np.degrees(Rotation.from_matrix(a @ b.T).magnitude()))


# change between frames and drift from the video's mean of the world rotation, centre and size
# a frame without a camera fix has no centre and size, its values there are nan
def world_series(frames, rotations, fixes, cameras, cell):
    world, centres, sizes = [], [], []
    for frame, rotation, fix, camera in zip(frames, rotations, fixes, cameras):
        turn = to_matrix(rotation)[0]
        world.append(turn @ np.asarray(camera["R"], np.float64).T)
        pose = (
            turn,
            np.asarray(frame["translation"], np.float64).reshape(3),
            np.mean(frame["scale"]) / downsample(frame),
        )
        # no camera fix, no world centre and size
        centre, size = (np.full(3, np.nan), np.nan)
        if fix is not None:
            centre, size = score.world_pose(pose, fix, camera)
        centres.append(centre)
        sizes.append(size)
    mean = Rotation.from_matrix(np.stack(world)).mean().as_matrix()
    centre, size = np.nanmean(centres, axis=0), np.nanmean(sizes)
    steps = range(1, len(world))
    nothing = [np.nan]
    return {
        "rot_change": nothing + [_angle(world[i], world[i - 1]) for i in steps],
        "rot_drift": [_angle(r, mean) for r in world],
        "trans_change": nothing
        + [float(np.linalg.norm(centres[i] - centres[i - 1])) / cell for i in steps],
        "trans_drift": [float(np.linalg.norm(c - centre)) / cell for c in centres],
        "scale_change": nothing + [100 * abs(sizes[i] / sizes[i - 1] - 1) for i in steps],
        "scale_drift": [100 * abs(s / size - 1) for s in sizes],
    }


# the flip kind of every frame of a row by the offline detector, empty where none, and its allowance
def flip_kinds(rotations, turns, keys, strides, allowance=None):
    flip = Flip(rotations, strides, turns, lambda i: voxel_lib.unpack(keys[i]))
    states, dominant = flip.detect_pose_flip(allowance)
    corrections = flip.predict_pose_fix_offset(states, dominant)
    corrections = flip.detect_shape_flip_in_pose(dominant, corrections)
    corrections = flip.detect_shape_flip(dominant, corrections)
    kinds = [""] * len(rotations)
    for fix in corrections:
        for frame in fix["frames"]:
            kinds[frame] = fix["turn"]
    return kinds, flip.allowance


# share of a video's frames of the given kinds, percent
def flip_share(kinds, chosen):
    return 100 * sum(kind in chosen for kind in kinds) / len(kinds)


# a row's kept series when its signature matches, else none
def cached(path, signature):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["signature"] == signature:
            return saved["series"]
    return None


# keep a row's series with its signature
def keep(path, signature, series):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"signature": signature, "series": series}))


# every frame's series of every row, with its flip kind
def write_frames(path, names, series, flips, order):
    keys = sorted({k for row in series.values() for k in row})
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", "row", "flip", *keys))
        for row in order:
            if row not in series:
                continue
            for index, name in enumerate(names):
                values = [series[row].get(k, [np.nan] * len(names))[index] for k in keys]
                writer.writerow((name, row, flips[row][index], *values))


# one line per video and row: flips per kind and every series' mean and spread
def write_summary(path, videos, order):
    keys = sorted({k for v in videos for row in v["series"].values() for k in row})
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        heads = ["category", "sequence", "cloud_ratio", "row", "run", "frames", "halved"]
        heads += [f"flips_{kind}" for kind in KINDS]
        writer.writerow(heads + [f"{k}_{stat}" for k in keys for stat in ("mean", "std")])
        for video in videos:
            head = video["head"]
            for row in order:
                if row not in video["series"]:
                    continue
                kinds = video["flips"][row]
                values = [head["category"], head["sequence"], head.get("cloud_ratio"), row]
                values += [head["runs"][row], len(kinds), head.get("halved", {}).get(row, (0,))[0]]
                values += [flip_share(kinds, (kind,)) for kind in KINDS]
                for key in keys:
                    series = np.asarray(video["series"][row].get(key, [np.nan]), np.float64)
                    values += [nanmean(series), float(np.nanstd(series))]
                writer.writerow(values)


# SAM3D against ours over the frames, one figure per kind: shape, sculpt, pose, texture
def draw_kinds(folder, title, series, flips, region, labels):
    import matplotlib.pyplot as plt

    shown = [row for row in ("sam3d", "ours") if row in series]
    legend = [labels[row] for row in shown]
    colors = [COLORS[row] for row in shown]

    # one line per shown row, flips of the given kinds marked
    def lines(name, label, note, limits=None, kinds=()):
        values = np.stack([series[row][name] for row in shown], axis=1)
        marks = [
            ([i for i, kind in enumerate(flips[row]) if kind in kinds], COLORS[row])
            for row in shown
        ]
        return Curve(label, values, legend, colors, limits=limits, marks=marks, note=note)

    higher, steadier = "higher is better", "lower and flatter is steadier"
    kinds = {
        "shape": [
            lines(f"acc_{region}_f_{TAU}", f"shape accuracy, F@{TAU}", higher, (0, 1)),
            lines(
                "cons_iou",
                "shape consistency, IoU",
                "higher and flatter is steadier, dotted: canonical flips",
                (0, 1),
                CANONICAL,
            ),
        ],
        "sculpt": [
            lines(SCULPT[2], f"sculpt, F@{TAU}", higher, (0, 1)),
            lines(SCULPT[0], "sculpt, precision", f"{higher}: shape on the true surface", (0, 1)),
            lines(SCULPT[1], "sculpt, recall", f"{higher}: seen surface covered", (0, 1)),
        ],
        "pose": [
            lines(
                "rot_drift",
                "rotation drift (deg)",
                f"{steadier}, dotted: pose flips",
                kinds=("pose",),
            ),
            lines("trans_drift", "translation drift (cells)", steadier, kinds=("pose",)),
            lines("scale_drift", "scale drift (%)", steadier, kinds=("pose",)),
        ],
        "texture": [
            lines("tex_cons_lpips", "texture consistency, LPIPS", "lower is steadier"),
            lines("tex_acc_lpips", "texture accuracy, LPIPS", "lower is closer to the photos"),
        ],
    }
    written = []
    for kind, curves in kinds.items():
        path = folder / f"{kind}.png"
        figure = draw_comparison(curves, title=f"{title}   {kind}")
        figure.savefig(path, dpi=DPI)
        plt.close(figure)
        written.append(path)
    return written


# the folder of one video in the report, its category or with its sequence when shared
def video_folder(out_dir, video, videos):
    category = video["head"]["category"]
    shared = sum(v["head"]["category"] == category for v in videos) > 1
    return out_dir / (f"{category}_{video['head']['sequence']}" if shared else category)


# one video's per frame csv, figures and tables in its folder
def write_video(out_dir, video, videos, order, labels, name, extra=(), figures=True):
    folder = video_folder(out_dir, video, videos)
    folder.mkdir(parents=True, exist_ok=True)
    head = video["head"]
    frames = folder / "frames.csv"
    write_frames(frames, video["names"], video["series"], video["flips"], order)
    title = f"{head['category']}   {head['sequence']}"
    shown = (video["series"], video["flips"], video["region"])
    drawn = draw_kinds(folder, title, *shown, labels) if figures else []
    runs = ", ".join(f"{row} `{run}`" for row, run in head["runs"].items())
    lines = [f"# {head['category']}   {head['sequence']}", "", runs, ""]
    lines += tables([video], order, labels) + ["", "*Sculpt over the video*", ""]
    lines += sculpt_table([video], labels) + list(extra)
    markdown = folder / f"{name}.md"
    markdown.write_text("\n".join(lines) + "\n")
    return [frames, *drawn, markdown]


# mean ± std of pooled values, and the mean
def _cell(values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return "-", np.nan
    return f"{values.mean():.3f} ± {values.std():.3f}", float(values.mean())


# mean ± std over videos, and the mean
def _spread(values):
    if not len(values):
        return "-", np.nan
    return f"{np.mean(values):.1f} ± {np.std(values):.1f}", float(np.mean(values))


# one column of one row over the videos that have the row
def _column(videos, row, name):
    present = [v for v in videos if row in v["series"]]
    if not present:
        return "-", np.nan
    if name == "flips_pose":
        return _spread([flip_share(v["flips"][row], ("pose",)) for v in present])
    if name == "flips_canonical":
        return _spread([flip_share(v["flips"][row], CANONICAL) for v in present])
    if name.startswith("acc_"):
        name = name.replace("acc_", "acc_{}_", 1)
        pooled = [v["series"][row][name.format(v["region"])] for v in present]
    else:
        pooled = [v["series"][row][name] for v in present]
    return _cell(np.concatenate(pooled))


# the shape, pose and texture tables of the rows over the videos, the best mean of each column
# in bold, as markdown lines
def tables(videos, order, labels):
    lines = []
    for title, cells in TABLES:
        heads = [f"{label} {'↓' if lower else '↑'}" for _, label, lower in cells]
        lines += [f"*{title}*", "", "| Method | " + " | ".join(heads) + " |"]
        lines.append("|---" * (len(cells) + 1) + "|")
        columns = [[_column(videos, row, name) for row in order] for name, _, _ in cells]
        for (_, _, lower), column in zip(cells, columns):
            means = [mean for _, mean in column if np.isfinite(mean)]
            best = (min if lower else max)(means) if means else None
            column[:] = [(f"**{text}**" if mean == best else text, mean) for text, mean in column]
        for index, row in enumerate(order):
            shown = [column[index][0] for column in columns]
            lines.append(f"| {labels[row]} | " + " | ".join(shown) + " |")
        lines.append("")
    lines.append(
        "Mean ± std over the frames of every video, flips in % of frames as mean ± std over the "
        "videos; the best mean of each column in bold. Accuracy on the whole cloud on DTC, the "
        "seen cloud on CO3D."
    )
    return lines


# the sculpt alone and SAM3D by part of the video, as markdown lines
def sculpt_table(videos, labels):
    lines = ["| | " + " | ".join(f"part {i + 1}" for i in range(PARTS)) + " |"]
    lines.append("|---" * (PARTS + 1) + "|")
    for row in ("ours", "sam3d"):
        present = [v for v in videos if row in v["series"]]
        for name in SCULPT:
            parts = [
                [nanmean(p) for p in np.array_split(np.asarray(v["series"][row][name]), PARTS)]
                for v in present
            ]
            means = np.nanmean(parts, axis=0) if parts else [np.nan] * PARTS
            label = f"{labels[row]}, {name.replace('sculpt_', '').replace(f'_{TAU}', f'@{TAU}')}"
            lines.append(f"| {label} | " + " | ".join(f"{m:.3f}" for m in means) + " |")
    return lines


# start scale from the cloud's spread over the one from its median radius, for one frame's cells
def cloud_ratio(keys, truth):
    unit, _ = score.unit_shape(keys)
    spread, median = score.start_scales(unit, truth.anchor)
    return float(spread / median)


# the videos whose cloud holds more than the object, as markdown lines
def cloud_notes(videos):
    flagged = [v["head"] for v in videos if v["head"].get("cloud_ratio", 0) > score.CLOUD_RATIO]
    if not flagged:
        return []
    names = ", ".join(f"{h['category']} ({h['cloud_ratio']:.2f})" for h in flagged)
    return [
        "",
        f"Clouds holding more than the object: {names}. Their two start scales disagree by more "
        f"than {score.CLOUD_RATIO}, so every row is placed from the median radius scale; the "
        "cloud's extra points still count against recall.",
    ]


# halved frames per video, markdown
def halved_notes(videos):
    lines = []
    for video in videos:
        head, count = video["head"], len(video["names"])
        parts = [
            f"{row} {found}/{count}" + (f" ({rejected} rejected)" if rejected else "")
            for row, (found, rejected) in head.get("halved", {}).items()
            if found
        ]
        if parts:
            lines.append(f"- {head['category']}: " + ", ".join(parts))
    if not lines:
        return []
    return [
        "",
        "Videos where SAM3D halved its grid over its voxel limit, measured back at full size; "
        "halved frames per row, rejected by the gate in brackets:",
        *lines,
    ]


# every object's figures of one kind tiled under a header saying how to read them
def draw_mosaics(out_dir, videos, labels):
    import io

    import matplotlib.pyplot as plt

    folders = [video_folder(out_dir, video, videos) for video in videos]
    written = []
    for kind, guide in GUIDE.items():
        images = [Image.open(folder / f"{kind}.png").convert("RGB") for folder in folders]
        width = max(image.width for image in images)
        height = max(image.height for image in images)
        columns = min(MOSAIC_COLUMNS, len(images))
        rows = -(-len(images) // columns)
        figure = plt.figure(figsize=(columns * width / DPI, MOSAIC_HEADER), dpi=DPI)
        figure.text(0.01, 0.62, guide, fontsize=8, color=MUTED)
        for x, row in zip((0.01, 0.2), ("sam3d", "ours")):
            figure.add_artist(plt.Line2D([x, x + 0.025], [0.25, 0.25], color=COLORS[row], lw=2.5))
            figure.text(x + 0.03, 0.2, labels[row], fontsize=8)
        buffer = io.BytesIO()
        figure.savefig(buffer, dpi=DPI, facecolor="white")
        plt.close(figure)
        top = Image.open(buffer).convert("RGB")
        mosaic = Image.new("RGB", (columns * width, top.height + rows * height), "white")
        mosaic.paste(top, (0, 0))
        for index, image in enumerate(images):
            mosaic.paste(
                image, ((index % columns) * width, top.height + (index // columns) * height)
            )
        path = out_dir / f"{kind}.png"
        mosaic.save(path)
        written.append(path)
    return written

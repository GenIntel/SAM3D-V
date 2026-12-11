# Consistency Reporter

## What is it?

The consistency reporter measures SAM3D per frame, the warm
starts and sculpting on the same frames of every video, on shape, pose and texture. It reads every
row from its records and runs no model. The measurement fixes and fits nothing per frame: the fixes
belong to the methods it compares, and no turn, flip or grid change of any method is undone. The
sculpting reporter measures its two rows with the same code (`src/lib/measurement.py`).

## Rows

Every video is a per frame run; every `dataset.frame_stride`-th frame of it is measured.

| Row | Method | Read from |
|---|---|---|
| `sam3d` | SAM3D per frame | the per frame run |
| `pose_only` | warm start, pose groups by RePaint | the latest `warm_start` run with that setting and the same frames |
| `shape_only` | warm start, shape by RePaint | same |
| `full` | warm start, every group by SDEdit | same |
| `ours` | sculpting | the latest `sculpting` run on this per frame run with the same frames: the sculpt of the evidence record after the frame plus its fill as the sculpting task builds it (`docs/core/sculpting.md`); a rejected frame keeps the last accepted object and its scale |

With `read_runs` set only the listed runs are read. A row without a matching run stays empty. When
the `ours` run has a burn-in (`docs/core/sculpting.md`), every row is reported from the first frame
after it, so all rows compare on the same frames; the measures against the frame before (shape and
texture consistency, pose change) have no value on that frame. The measurement cache holds every
frame, the cut is made after it.

## Method

**Ground truth.** The dataset's cloud: on DTC sampled from the scanned mesh over the whole surface,
with a seen flag per point from the ring's cameras; on CO3D the shipped cloud, which covers the seen
side only and is stereo, so its numbers compare methods with each other.

**Placement.** Each row's video gets one placement onto the cloud: the frames of every `every`-th
frame are fitted (FPFH descriptors matched by RANSAC, refined by a two way ICP,
`shape_score.register_keys()`), each fit is applied to every second frame, and the one whose cell
centres score the best median F@2 (`shape_score.quick_f()`) is kept.

**Shape.**
- Consistency: cell IoU and Chamfer in cells between frame t and frame t-1, in the grid as they are.
- Accuracy: F@1 and Chamfer in cells of every frame under the placement, on the whole cloud (DTC) or
  the seen cloud (CO3D). Every region and IoU, precision and recall go to the csv. The tables and
  figures show F-score, precision and recall at `TAU` in `lib/measurement.py`, one cell; the cache
  and the csv keep them at one and two cells, so `TAU = 2` shows F@2 from the cache. The placement
  is ranked by F@2.
- Sculpt: our sculpt alone under our placement, and every other row's shape under its placement, by
  one formula: precision@1 over all points, recall@1 over the cloud's seen region, F@1 of the two.

**Cloud check.** A cloud that holds more than the object (floor, background) inflates the start
scale taken from its spread and breaks the placement. Per video, the start scale from the cloud's
spread is set against the one from its median radius, on SAM3D's first frame
(`shape_score.start_scales()`); above `CLOUD_RATIO` (1.5) every row's fits of that video start from
the median radius scale, and the video is listed under the clouds holding more than the object. The
extra points stay in the cloud and count against recall for every row. A video under the ratio is
measured as before.

**Halved frames.** Above its voxel limit SAM3D halves its grid: the cells are squeezed into half the
extent, the mesh with them, and the scale is doubled (`downsample_factor` 2 in the record). Such a
frame is measured back at full size: its cells spread over the full grid and pruned as SAM3D prunes
(`voxel.restore()`), its mesh grown around the same centre (`voxel.unshrink()`), its scale divided by
the factor. A rejected frame of ours keeps the factor of the object it shows. The videos with halved
frames are listed with the count per row and how many the gate rejected.

**Flips.** The offline detector (`lib/flip.py`, true cameras, both shape steps on) on each row's
rotations and cells, every row of a video against the jump allowance of SAM3D's row, frames per
correction kind: `pose` (the rotation flipped, the canonical
placement stayed) is the pose flip, `pose and shape` and `shape` (the shape turned in its grid) the
canonical flip, `unknown` in the csv.

**Pose.** Per frame in the world: the rotation with the true camera taken out, and the object's
centre and size through the frame's pose, MoGe's camera corrected onto the true one from the frame's
pointmap against the true depth, and the true camera. Change between frame t and t-1 and drift from
the video's mean: rotation in degrees, translation in cells of the ground truth grid, scale in
percent.

**Texture.** Meshes rendered with their vertex colours and no lighting (`lib/texture_score.py`).
Each frame's mesh is first cut to the row's shape of that frame, the faces within one cell of its
cells (`voxel.faces_near`), so texture is scored on the same object as shape. For a row whose
shape is the frame's own cells the cut keeps every face; for ours it keeps the frame's mesh over
the sculpt and the fill.
- Consistency: frame t's and frame t-1's mesh from 8 cameras around the canonical grid plus top and
  bottom, PSNR and LPIPS (AlexNet) where both show surface.
- Accuracy: frame t's mesh under the row's placement rendered into the true camera of every
  measured frame, against that frame's photo inside the mask.

## Files

`src/reporters/consistency.py`   the reporter, registered as `consistency`, reading the `per_frame_reconstruction` records.

`src/lib/measurement.py`   the rows, the measurement, the per frame csv, the figure and the tables.

`src/lib/shape_score.py`   `Truth`, `register_keys()`, `quick_f()`, `place()`, `score_shape()`, `grid_change()`, `camera_fix()`, `world_pose()`.

`src/lib/texture_score.py`   `render()`, `view_camera()`, `canonical_views()`, `compare()`.

`config/tasks/consistency.yaml`   the reporter's settings.

## Usage

    sam3dv results consistency -c tasks/consistency

On CO3D the frames of the sculpting runs are `--set dataset.frame_stride=4`; on DTC add the
overrides in the usage line of the config. Pick runs with
`--set 'tasks.consistency.runs=[<per frame run>, <per frame run>]'`.

## Configuration

`runs` the per frame runs to measure, the latest of each sequence when null; `read_runs` the runs
the other rows read, the latest matching run when null; `every` the frame step
of the candidate placements; `workers` the processes measuring the frames; `fit_workers` the processes fitting the placements; `figures` draws each object's four figures, off writes no png at all; `mosaics` writes one figure per kind with every object, read with `figures` on; `cache` the folder,
under `eval/consistency/`, that keeps each row's shape and texture series per run and sequence;
`temporal_window` and `strides` the offline detector's windows; `border_pixels` the mask erosion of
the camera correction.

## Outputs

Written under `<dataset.root_dir>/eval/consistency/report/`:

    consistency.md        Table 1, SAM3D against our methods (offline fix, online fix, sculpting), and
                          Table 2, the warm start ablation (none, pose only, shape only, full), each in
                          shape, pose and texture blocks: shape consistency, shape accuracy, canonical
                          flips, pose flips, pose consistency, scale drift, texture consistency, texture
                          accuracy, mean ± std, the best mean of each column in bold; the sculpt by part
                          of the video; the clouds holding more than the object and the halved frames
    consistency.csv       per object and row: its cloud check, halved frames, flips per kind, every
                          series' mean and spread
    shape.png, sculpt.png, pose.png, texture.png
                          every object's figure of that kind under a header saying how to read it, with
                          `mosaics` on
    <category>/           one folder per object, `<category>_<sequence>` when a category has several
        consistency.md    the same tables for this object
        frames.csv        every frame's series per row, with its flip kind
        shape.png         shape accuracy F@1 and shape consistency IoU, canonical flips dotted
        sculpt.png        the sculpt alone: F@1, precision, recall
        pose.png          rotation, translation and scale drift, pose flips dotted
        texture.png       texture consistency and accuracy, LPIPS
                          (the four figures with `figures` on)

Every figure draws SAM3D per frame (orange) against ours (blue), each line's mean in the legend and
above each panel which way is better.

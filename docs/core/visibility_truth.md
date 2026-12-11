# Visibility Truth Task

## Context
The visibility labeling labels SAM3D's cells and tokens as seen, not seen or unknown per frame. This task measures how accurate those labels are. On DTC every sequence comes with the scanned mesh of its object, placed in the world by the true object pose, and the true camera of every frame, so the cells a camera truly sees can be computed and the labels scored against them.

The true labels need a correspondence between SAM3D's cells and the scanned surface that does not come from the labeling. So every frame's shape is placed on the scan by its geometry alone, without the pointmap, the photo or any pose of the labeling.

## Method

The method has 5 steps per frame:
1. Place the frame's SAM3D shape (processed cells) on the sequence's ground truth cloud with the shape alignment of `lib/shape_score.py`: every cube rotation of the principal axes is a start, each start is refined by a two way ICP on a subset and scored by its two way distance, and the best start is refined on every point. This gives unit cells to the world.
2. Check the placement is unambiguous: the best start with a rotation more than `distinct_degrees` away from the winner is the other placement. A frame whose other placement's distance is below `ambiguity_ratio` times the best's is ambiguous, since a near symmetric object can turn about its axis.
3. Label every placed cell. A cell whose nearest cloud point is further than `surface_cells` cells is off the surface and gets no true label. A cell on the surface is truly seen if its nearest cloud point is seen from the frame's true camera: it projects into the image, inside the frame's true mask, and the first hit of the scanned mesh along the camera ray is that point within `dtc.REACH`. Otherwise it is truly not seen. A token is truly seen if it holds a truly seen cell, with the labeling's token rule.
4. Score each labeling run against the truth, per cell and per token, over the elements with a true label: the confusion counts of seen against not seen, accuracy, balanced accuracy, precision, recall and F1 of seen. Elements the labeling left unknown are counted apart, not as seen or not seen.
5. Compare each labeling's pose with the placement, both in the world through `Frame.to_world`: the rotation difference in degrees, the shift of the shape centre in cells of the placement, and the scale ratio.

## Code
- `src/tasks/visibility_truth.py`: the task, registered as `visibility_truth`, and its maths. `place_shape()` the placement and its ambiguity, `true_cells()` the true cell labels and their distance to the surface, `visible()` the seen test of `dtc.seen_counts` plus the true mask, `confusion()`, `metrics()` and `pool()` the scores, `world_pose()`, `camera_pose()` and `pose_error()` the pose conversions and errors, `frame_set()` and `table()` the sequence's table. The task reads a per frame run and its labeling runs of one sequence, places the frames in parallel, labels and scores every frame both labelings hold, and writes the true labels and the record.
- `src/lib/shape_score.py`: `coarse_starts()` and `fit_shape()` are the two halves of `align()`, the placement reads both.
- `src/reporters/visibility_truth.py`: collects every record's table, and adds the rows named `all` pooling every sequence's newest run.
- `config/tasks/visibility_truth.yaml`: `run` and `sequence` name the per frame run, `labels` maps each labeling source to its run, `fitted` and `sam3d_pose`. `surface_cells`, `distinct_degrees` and `ambiguity_ratio` set steps 2 and 3, `workers` the frames placed at once. DTC is reached by setting the dataset roots and the subset.
- The task runs on the CPU.

```
sam3dv infer -c tasks/visibility_truth --set dataset.root_dir=data/dtc_prep --set dataset.raw_dir=data/dtc --set dataset.categories=null --set inference.subset=test --set 'tasks.visibility_truth.run="<run>"' --set 'tasks.visibility_truth.sequence="<sequence>"' --set 'tasks.visibility_truth.labels.fitted="<run>"' --set 'tasks.visibility_truth.labels.sam3d_pose="<run>"'
sam3dv results visibility_truth -c tasks/visibility_truth --set dataset.root_dir=data/dtc_prep
```

## Output

Written under `<dataset.root_dir>/eval/visibility_truth/`, keyed by a run id.

    <task>.<subset>.<run_id>.json                  the record
    <task>.<subset>.<run_id>.config.yaml           the resolved config that produced it
    <run_id>/<sequence>/<frame>/visibility.npz     the true labels of one frame
    report/visibility_truth.csv, .md               the reporter's table

`visibility.npz` holds the keys of the labeling's `visibility.npz`, so any label set can be scored against it:

**cells**, **cell_labels:** SAM3D's shell cells on the 64^3 grid and their true class
**tokens**, **token_labels:** the raster index of every 16^3 token that holds a cell, and its true class
**rotation**, **translation**, **scale:** the placement as a camera pose, p_cam = (unit * s) @ M + t

Classes are `0` no true label (a cell off the surface, or a token without a seen cell that holds one), `1` seen, `2` not seen. The labels of ambiguous frames are written too, only the record marks them.

The record holds the settings, `table`, the sequence's table the task also prints, and one row per frame: `ambiguous`, `align_ratio`, `align_distance_cells` (the best start's two way distance), `align_scale`, the cell counts off the surface, seen and not seen, the median distance of the cells to the surface, the token counts, and per labeling source its `kept` flag, the cell and token counts and scores, and the pose errors.

The table's frame sets are `all` (every unambiguous frame), `kept` (the unambiguous frames the labeling's gate kept) and `ambiguous` (the ambiguous frames, scored apart). `unknown` is the share of elements with a true label that the labeling left unknown, `off_surface` the share of cells without a true label.

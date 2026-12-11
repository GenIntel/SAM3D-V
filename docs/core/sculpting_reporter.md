# Sculpting Reporter

## What is it?

The sculpting reporter measures every sculpting run against SAM3D per frame on the run's frames, on
shape, pose and texture. It measures its two rows with the same code and in the same way as the
consistency reporter (`docs/core/consistency_reporter.md`), and adds what only the sculpting run
has: accuracy per region against SAM3D per video, the frames ours beats SAM3D's same frame, our final
object against SAM3D's best and worst frame, and the frames the gate accepted.

## Rows

- **SAM3D:** the run's frames of its recorded per frame run (`raw_run`).
- **Ours:** the sculpt of the evidence record after the frame (cells with at least `sculpt_views`
  observations and occupancy above `o_min`) plus its fill, replayed from the run's saved probe units
  and voxels as the task builds it: each unit's cells from the last accepted frame that saw it,
  starting from the burn-in's anchor, without those the sculpt holds or the record calls empty; a
  rejected frame keeps the last accepted object and its scale.

With a burn-in both rows are reported from the first frame after it; the measures against the frame
before (shape and texture consistency, pose change) have no value on that frame.

## Method

The measurement of `docs/core/consistency_reporter.md`: one placement per row and video, shape
consistency and accuracy, the sculpt alone, flips by the offline detector, pose change and drift in
the world, texture between frames and against the photos.

## Files

`src/reporters/sculpting.py`   the reporter, registered as `sculpting`; also the video helpers the consistency reporter uses (ground truth, frame loader, camera correction, measuring the rows of a video).

`src/lib/measurement.py`   the shared measurement, per frame csv, figure and tables.

## Usage

    sam3dv results sculpting -c tasks/sculpting

On DTC add the overrides in the usage line of `config/tasks/sculpting.yaml`. Pick runs with
`--set 'tasks.sculpting.report.runs=[<run>, <run>]'`.

## Configuration

`report.cache` the folder, under the task folder, that keeps each row's shape and texture series per
run and sequence; `report.workers` the processes measuring the frames; `report.fit_workers` the processes fitting
the placements; `report.mosaics` writes one figure per kind with every object, off for many
objects; `report.every` the frame
step of the candidate placements; `report.runs` the runs to measure, the latest of each sequence when
null. The flip detector uses the task's `temporal_window` and `strides`, the camera correction
`seen.border_pixels`.

## Outputs

Written under `<dataset.root_dir>/eval/sculpting/report/`:

    sculpting.md          the shape, pose and texture tables for SAM3D and ours over every object, as
                          the consistency reporter writes them, the sculpt by part of the video, shape
                          accuracy F@1 per object and region with wins, final object against SAM3D's
                          best and worst frame and accepted frames, the clouds holding more than the object and the halved
                          frames (as `docs/core/consistency_reporter.md` measures them)
    sculpting.csv         per object and row: its cloud check, halved frames, flips per kind, every
                          series' mean and spread
    shape.png, sculpt.png, pose.png, texture.png
                          every object's figure of that kind, with `report.mosaics` on
    <category>/           one folder per object: sculpting.md (its tables and accuracy per region),
                          frames.csv, shape.png, sculpt.png, pose.png, texture.png

# Baselines

## What is it?

Five other methods run on our sequences and measured by our code: MV-SAM3D, Lift4D, V2M4, Stream3D and
ReconViaGen. Each task runs the method's own code unchanged, on the frames of one sequence in time
order with the dataset's masks, and writes the method's object in the per frame runner's frame form
(cells and mesh under `object/`), so the measurement reads it like any of our outputs. Methods that
give an object per frame (Lift4D, V2M4) also write a per frame run, and Stream3D writes one object
per chunk.

| Task | Method | What it gives | Object |
|---|---|---|---|
| `mv_sam3d` | MV-SAM3D, Li et al. 2026 | SAM3D denoised once per view, velocities fused by attention entropy and visibility, Depth Anything 3 cameras | the fused object |
| `lift4d` | Lift4D, Litman et al. 2026 | causal SAM3D per frame with a latent warm start, then a deformable Gaussian fit with Stable Zero123 guidance | the canonical Gaussians as a mesh, every frame's deformed state |
| `v2m4` | V2M4, Chen et al. 2025 | a TRELLIS mesh per frame, re-posed onto its frame and registered to the first frame's topology, one texture | the rest frame, every frame's registered mesh |
| `stream3d` | Stream3D, Zhou et al. 2026 | SAM3D over overlapping chunks, frames picked and fused per token by an evidential memory | the last chunk's object, every chunk's object |
| `reconviagen` | ReconViaGen, Chang et al. 2026 | VGGT features condition TRELLIS, cameras estimated against the object and the latent refined | the textured mesh |

MV-SAM3D and Depth Anything 3 are submodules (`submodules/mv-sam3d`, `submodules/Depth-Anything-3`,
conda env `da3`). Lift4D, V2M4, Stream3D and ReconViaGen run from their own code and conda envs,
the paths set in each config (`code`, `env`).

## Files

`src/tasks/mv_sam3d.py`, `lift4d.py`, `v2m4.py`, `stream3d.py`, `reconviagen.py`   the tasks, registered under these names.

`tools/lift4d_export.py`   rebuilds a finished Lift4D model and writes its canonical and per frame Gaussians, run in the lift4d env.

`tools/reconviagen_run.py`   ReconViaGen's refined reconstruction without its UI, run in the reconviagen env.

`tools/stream3d_da3.py`   Depth Anything 3 over the stream, written as Stream3D reads it.

`src/reporters/mv_sam3d.py`   measures every single object alone against SAM3D's worst and best frame and our final object.

`src/reporters/v2m4.py`, `src/reporters/stream3d.py`   the same measurement over V2M4's and Stream3D's records.

`src/reporters/stream3d_consistency.py`   Stream3D's chunk objects on the consistency measures, against SAM3D and ours at the chunks' frames.

`config/tasks/mv_sam3d.yaml`, `lift4d.yaml`, `v2m4.yaml`, `stream3d.yaml`, `reconviagen.yaml`   one config per task, its report settings in its `report` or `consistency` block.

## Usage

```
sam3dv infer -c tasks/<task> --set tasks.<task>.sequence=<sequence>
sam3dv results mv_sam3d -c tasks/mv_sam3d
sam3dv results mv_sam3d -c tasks/mv_sam3d --set "tasks.mv_sam3d.report.baselines=[lift4d,reconviagen]"
sam3dv results v2m4 -c tasks/v2m4
sam3dv results stream3d -c tasks/mv_sam3d
sam3dv results stream3d_consistency -c tasks/stream3d --set 'tasks.stream3d.consistency.raw_runs=[<run>]' --set 'tasks.stream3d.consistency.ours_runs=[<run>]'
```

On DTC every task takes the overrides in its config header. On CO3D the measured frames are the
sculpting run's, `--set dataset.frame_stride=4`.

## Configuration

`sequence` names the sequence. `mv_sam3d` and `reconviagen` take `views`, the number of frames used,
`null` for every frame; `mv_sam3d` picks them by `selection` (`even`, `random`, `best` or `worst`,
the last two by SAM3D's shape accuracy per frame in `scores`, the reporter's `sam3d_alone` file).
Every other key is the method's own setting at its released default, named in the config.

## Measurement

Every object is measured by `lib/measurement.py`, the code of the consistency and sculpting
reporters, as a row of one frame: one placement fitted under `report.seeds` RANSAC seeds with the
best ranked kept, shape accuracy against the dataset's cloud, texture accuracy of its mesh against
every frame's photo, on the frames of the sculpting run. Nothing is fitted or repaired per frame.
Single objects have no consecutive frames, so they enter the accuracy table only.

## Outputs

Written under `<dataset.root_dir>/eval/<task>/`, keyed by a run id.

    <task>.<subset>.<run_id>.json           the record, the frames used and the object's pose
    <task>.<subset>.<run_id>.config.yaml    the resolved config that produced it
    <run_id>/<sequence>/                    the method's own outputs and object/
    report/                                 mv_sam3d.md and mv_sam3d.csv of the reporter

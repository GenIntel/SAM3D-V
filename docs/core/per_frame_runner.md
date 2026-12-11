# Per Frame Runner

## What is it?

The per frame runner is what makes a video reachable by SAM3D. It walks the frames of one sequence,
sends each one through the wrapper on its own, and writes the pose of every frame into a single
record. Every visualization tool reads that record, so this runs first and the tools come after.

Nothing is carried from one frame to the next and the seed is the same throughout, so a difference
between two frames comes from the model only.

## Files

`src/tasks/per_frame_reconstruction.py`   the task, registered as `per_frame_reconstruction`, which loads the method once and loops the frames. A task built on it fills four hooks, `_on_sample` before each frame is sampled, `_on_output` on each output before it is recorded, `_on_frame` after each frame and `_on_sequence` after the sequence, whose return joins the result.

`config/tasks/sam3d_per_frame.yaml`   the config for a run, holding the sequence, the subset and which heavy outputs to keep.

## Usage

`sam3dv infer -c tasks/sam3d_per_frame`

## Configuration

`sequence` names the CO3D sequence, quoted.

`save` is ten independent switches. Pose and the estimated camera always go into the record:

| switch | what it writes |
|---|---|
| `voxels` | `coords_raw.npy` and `coords_processed.npy`, the sparse voxel lists before and after the pipeline's cleanup, about 0.3 MB a frame |
| `pointmap` | `pointmap.npy`, the depth conditioning MoGe produced, about 3 MB a frame |
| `pointmap_colors` | `pointmap_colors.npy`, the photo colour of every pointmap point, read by the pointmap viewer and the labeling figures, about 3 MB a frame |
| `splat` | `splat.ply`, about 21.5 MB a frame |
| `mesh` | `mesh.npz`, the surface with one colour per vertex in the frame the pose applies to, positions quantized to 16 bits inside its box (at most 0.0005 cells off), written and read by `lib/mesh.py`, about 4.5 MB a frame |
| `attention_stage1` | `attention_stage1.npz`, the stage 1 cross attention of the shape and pose queries, about 25 MB a frame for each block |
| `attention_stage2` | `attention_stage2.npz` and `attention_stage2_coords.npy`, the stage 2 cross attention, about 13.8 MB a frame for each block |
| `latent_stage1` | `latent_stage1.npz`, the stage 1 latent the frame generated, one array per group: `shape`, the 4096 shape tokens of the 16^3 grid in raster order, and the four pose groups, about 0.13 MB a frame |
| `latent_stage2` | `latent_stage2.npz`, the stage 2 latent, `feats` one row per voxel and `coords` its batch index and cell, about 0.7 MB a frame |
| `condition_input` | `condition_input.npz`, the condition the frame was read with: the photo, mask and MoGe pointmap, each cropped around the object and as the full frame, at 518 by 518, with the pointmap's scale and shift. Stage 2 reads its photo and mask entries. About 18 MB a frame |

The first five on is about 32 MB a frame, so a 202 frame sequence is about 6.5 GB.

An attention switch that is off also skips the capture, so its extra passes are not run.

**About attention record:**

Recording attention is expensive on all 24 blocks and 3 flow times, so we record the full attention only on 12 frames, and every other frame saves **Block 11 at time 0.75**, since it seems to be the best block and time for all frames.

The reasoning is that we recorded the full grid for each frame and realized the decision on the block does not change significantly, so keeping the full grid on a lower number of frames like 12 makes recording at least 10 times faster.

If the full grid is needed for each frame, one can simply set `full_frames: 202`, but it is very expensive.

The selected block and time can also be changed in the config file.

## Outputs

Written under `<dataset.root_dir>/eval/per_frame_reconstruction/`, keyed by a run id so two runs
never overwrite each other.

    <task>.<subset>.<run_id>.json           the record
    <task>.<subset>.<run_id>.config.yaml    the resolved config that produced it
    <run_id>/<method>/<sequence>/<frame>/   whatever the save block enabled

## The record

One json per run. It carries the sequence, which save switches were on, and one result per method.

Each result holds the frame count, the number skipped, a provenance block, and one entry per frame:

| field | meaning |
|---|---|
| `sequence`, `frame` | which frame the entry belongs to |
| `rotation` | quaternion, four numbers |
| `translation` | three numbers, in the decoder's own units |
| `scale` | three numbers, identical to each other |
| `downsample_factor` | needed to interpret `scale`, since the pipeline folds it back into the predicted size |
| `intrinsics` | the camera MoGe estimated for the frame, a 3x3 normalised matrix |
| `image_size` | height and width of the frame, which turns `intrinsics` into pixels |

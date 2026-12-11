# Sculpting

## What is it?

The sculpting task builds one object over a sequence. It runs SAM3D on every frame in order, each
frame started from the previous output, and holds the shape tokens a per cell evidence record calls
certain, so every frame is generated around what earlier frames saw. A burn-in over the first
frames picks the frame the object starts from. What each frame sees comes from SAM3D's own
visibility probe, read during the frame's sampling. Stage 2 holds the texture of
known cells, so it stays steady from frame to frame. The object is the sculpt, the cells seen often
enough and occupied, filled unit by unit by the last accepted frame that saw the unit.

The start is full latent SDEdit (Meng et al. 2022, arXiv:2108.01073), the hold is RePaint (Lugmayr
et al. 2022, arXiv:2201.09865) on chosen tokens, the evidence record follows Artur's uncertainty
brief with its split readouts, the burn-in is named after the burn-in of MCMC sampling, whose first
samples are dropped.

## Method

**Burn-in.** The first `burn_in` frames run as SAM3D per frame: no start from the previous frame, no
hold, no gate. Each one's seen, carved and voted cells, latent and stage 2 features are kept aside,
not written into the records. After the last of them, the frame whose cells agree most with the
others (mean IoU) is the anchor. The records, the fill memory and the gate's last accepted frame
start from the anchor alone, the other burn-in frames are dropped; the next frame starts from the
last burn-in frame's latent with the anchor's shape, holds the anchor's certain tokens and, in
stage 2, the anchor's features. `burn_in: 0` starts from the first frame.

Per frame after the burn-in, in order:

1. **Generate.** Stage 1 starts from the previous frame's latent blended into the noise by `weight`,
   the flow run from `t0`, the flip fixed rotation carried when `flip_fix` is on. With
   `guidance.strength` above zero, every step also pulls the velocity of the `guidance.groups`
   toward the carried frame's latent of those groups, `v - strength (x_t - x_prev)`, the rotation
   flip fixed (Grasp in Gaussians, Aytekin et al. 2026, arXiv:2604.12929). Held tokens start
   from their own latent and are steered onto it over every step before `hold.t0`. Stage 2 decodes
   the frame's mesh from noise, cells of the previous accepted frame steered onto its stage 2
   features by `texture.hold`: `certain`, the record's certain cells over every step; `gate`, every
   cell while t is below `tau_max (1 - p) c`, p its visibility from the stage 2 probe read at the
   frame's first steps and c its texture certainty; `both`, certain cells over every step and the
   others gated; `none`. The texture certainty is `min(looks, full_looks) / full_looks` times one
   minus the variance of the cell's seen, normalised stage 2 features (`TextureRecord`).
2. **Seen part.** With `seen.source: probe` the seen cells come from the visibility heads read
   during the frame's own sampling (`VisibilityHead`, `docs/core/visibility_online.md`): the cells of
   every unit of head `seen.probe.stage` (1 per 16^3 token, 2 per 32^3 cell) whose visibility
   reaches `seen.probe.threshold`. With `ray_cast: probe` the carved cells come from the same
   units: every cell of a seen unit the frame leaves empty, no pose, ray or pointmap.
   `ray_cast: none` skips the carving. The offline options, `seen.source: fit`, a cast `ray_cast` or `gate: vsd`, instead
   label every frame as the visibility labeling does (`docs/core/visibility_labeling.md`),
   against the noise model built once from the recorded per frame run `raw_run`, which places its
   pointmaps with the dataset's cameras and depth. `ray_cast: fitted` casts from the pose fitted
   onto the frame's pointmap, `ray_cast: sam3d_pose` from SAM3D's own pose without a fit; with
   `seen.source: fit` the seen cells are that cast's seen labels, and the carved cells come from
   the same cast. A frame the dataset gives no usable depth cannot be cast: it is generated
   like any other but updates nothing and is not carried, as a rejected frame.
3. **Gate**, by `gate`. `agreement`: the share of cells the frame keeps from the last accepted
   frame (IoU) is at least `agreement_min`, which rejects a frame whose shape SAM3D re-normalised
   to another size in the grid. `vsd`: the frame's VSD against the past frames' median minus their
   spread above it, which needs a cast. `none` accepts every frame. The first frame and the burn-in
   frames pass. A rejected frame is not carried: the next frame starts from the last accepted one.
4. **Record.** An accepted frame adds one observation to every seen cell (α), one to every carved
   cell (β), and a decayed vote of SAM3D's prediction to every cell near the shape outside held
   tokens. A rejected frame changes nothing. Observations are capped at `evidence.cap`. Seen cells
   also enter the texture record. With a cast (`ray_cast: fitted` or `sam3d_pose`) a carved cell is an
   empty cell a core mask ray crosses before its first hit, more than the noise model's half
   distance in front of it.
5. **Hold.** A cell is certain when it has at least `e_min` observations, occupancy above `o_min`
   and conflict of SAM3D's votes at most `hold.c_max`. A token with `hold.token_cells` certain cells
   is held from the next frame, on the latent of the frame it turned certain. A token that stops
   being certain is let go.
   `hold.select: random` is a control: it holds as many tokens as the record calls certain, but
   drawn among the frame's occupied tokens in a random order fixed over the video (`hold.seed`),
   so the held set has the same size and persistence and only its choice differs.
   `hold.select: coin` holds every token of the grid with one chance in two, drawn again on
   every frame.
6. **Release**, when `release.enabled`. Each held token's residual is the distance between the model's own
   estimate and the held latent. A token above the held tokens' noise bound for `release.frames`
   frames running is freed and cannot be held for as many frames.

Every accepted frame also updates a fill memory, which starts from the anchor's cells: in the
probe units the frame sees (`seen.probe.stage` and `threshold`), the frame's cells replace the
memory's, and the units it does not see keep theirs (`sculpting.update_fill()`). Each unit so holds the
shape of the last frame that saw it, and a unit no frame sees keeps the anchor's.

After the last frame the object is written: the sculpt, cells with at least `sculpt_views`
observations and occupancy above `o_min`, and the fill, the memory's cells the sculpt lacks, without
those the record calls empty: carved (at least `e_min` observations and occupancy at most `o_min`) or
voted free by SAM3D's frames more often than occupied (`Evidence.fill()`). The final mesh is the last
accepted frame's mesh cut to sculpt and fill, the faces within one cell of the object
(`mesh.write_cut()`), the same mesh the texture measurement scores at that frame.

## Files

`src/tasks/sculpting.py`   the task, registered as `sculpting`. It is the warm start task with its hooks filled: `_on_sample` attaches the probe, `_on_output` keeps the frame's row, latent and probe visibility, `_on_frame` labels, gates, updates the record and sets the next frame's start and hold, `_on_sequence` writes the object and its mesh.

`src/lib/evidence.py`   `Evidence`, the capped counts with `occupancy()`, `evidence()`, `conflict()`, `certain()`, `tokens()` and `sculpt()`.

`src/lib/sculpting.py`   `dynamic_gate()`, `cell_tokens()`, `Memory`, the held tokens with their latents and the release, and `TextureRecord`, each cell's seen stage 2 features and their certainty.

`src/lib/visibility_labeling.py`   `raycast()` with a `margin` also returns the carved cells, for the offline options.

`src/methods/sam3d.py`   `warm_start["hold"]`, the held latent, token mask and `t0`, and `hold_residual`; `pose_guidance`, the pulled groups' latent and strength; `slat_hold`, the held stage 2 cells, their features and an optional gate of hold times.

`config/tasks/sculpting.yaml`   the config for a run and for its report.

## Usage

The recorded per frame run must have saved voxels, pointmaps and meshes.

    sam3dv infer -c tasks/sculpting
    sam3dv results sculpting -c tasks/sculpting

## Configuration

`burn_in` is the number of burn-in frames. `guidance` holds the pose pull's `strength`, 0 off, and
the `groups` it pulls. `sequence` and `raw_run` name the sequence and the per frame run the reporters compare against,
also the offline options' noise model. `mode`, `t0`, `weight`, `groups`, `flip_fix`, `temporal_window` and `strides` are the warm
start task's keys, `docs/core/sam3d_wrapper.md`. `hold`, `release`, `evidence`, `sculpt_views`,
`gate`, `agreement_min` and `texture` set the steps above. `seen` holds `source`, the `probe` block (`heads`, a
folder of `stage1_<kind>.pt` and `stage2_<kind>.pt`, `kind`, `stage`, `threshold`) and the
visibility labeling's `ray_cast`, `reference`, `reference_stride`, `border_pixels`, `noise` and
`fit`. The save block must keep voxels, read by the record, pointmap, read by the offline options,
and mesh, read by the final mesh. `report` is the
reporter's, `docs/core/sculpting_reporter.md`. `dataset.frame_stride` skips frames.

## Outputs

Written under `<dataset.root_dir>/eval/sculpting/`, keyed by a run id.

    <task>.<subset>.<run_id>.json                   the record
    <task>.<subset>.<run_id>.config.yaml            the resolved config that produced it
    <run_id>/<method>/<sequence>/<frame>/           the saved files, evidence.npz, visibility.npz
                                                    with the offline labels, probe.npz with the probe,
                                                    texture.npz (stage 2 cells and their texture
                                                    certainty) with a gated texture hold
    <run_id>/<method>/<sequence>/object/cells.npz   sculpt and fill, packed cell keys
    <run_id>/<method>/<sequence>/object/mesh.npz    the final mesh

## The record

The per frame record's fields, plus per frame `agreement`, `margin` for an accepted frame of the
offline options, with the offline labels their numbers (`vsd`, `vsd_before`, the fit and the label counts), `added` for the gate, `held`, `new`, `released` and `dropped` for the hold,
and `sculpt`, the sculpt's cells after the frame. The result adds `warm_start`, `raw_run` and
`sculpting`, the settings the viewer and the reporter read the run with, among them `burn_in`: its
frames and the anchor's frame name.

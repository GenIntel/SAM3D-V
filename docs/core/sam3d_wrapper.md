# SAM3D Wrapper

## What is it?

The wrapper is the one place SAM3D is reached from. It builds the inference pipeline the checkpoint
config names, and turns one masked frame into one reconstructed object.

## Files

`src/methods/sam3d.py`   the method class, registered as `sam3d`, holding the pipeline and the two calls a caller makes.

`src/lib/sam3d.py`   the model side maths, the parts the pipeline computes and does not hand back.

`config/methods/sam3d.yaml`   config for the method with overrides.

## Usage

The wrapper is not run on its own, a task drives it.

    method = METHODS.from_config("sam3d", cfg)
    method.load()                          # once per process
    out = method.predict_object(sample)    # per frame, sample carries rgb and mask

Stage 1 and stage 2 are also reachable apart, which is what the stage 2 task runs on.

    structure = method.predict_structure(sample)                       # stage 1 alone
    out = method.predict_from_structure(sample, structure["coords"])   # stage 2 over given voxels

The stage 1 shape can be frozen, which is what the naive consistent voxel task runs on. While
`frozen_shape` holds a shape latent, stage 1 starts the shape there with zero velocity and only the
pose is generated. `None` gives the normal run.

    method.frozen_shape = method.ss["latents"]["shape"]   # the shape of the frame just run

The stage 1 start can be taken from a previous latent, which is what the warm start task runs on.
While `warm_start` holds a `mode`, a `t0`, a `weight` and a `latent` of chosen groups, those groups
start from it. `sdedit` blends them into the start as `(1 - weight) noise + weight latent` and runs
the flow from `t0`, the groups not given start from noise. `repaint` runs the full flow and, before
`t0`, steers each given group so every step lands on `(1 - t) noise + t latent`. Its blend is the
time itself, so the hold ends at weight `t0` and `weight` is not read. `None` gives the normal run.

    latent = {"shape": method.ss["latents"]["shape"]}   # the groups to carry
    method.warm_start = {"mode": "sdedit", "t0": t0, "weight": weight, "latent": latent}

A warm start may also carry a `hold`: a shape `latent`, a token `mask` and a `t0`. The masked
tokens start from the held latent the way the mode starts its groups, and before the hold's `t0`
every step lands them on `(1 - t) noise + t latent`, the other tokens left to the model. At each
held step `hold_residual` keeps every token's distance between the model's own estimate and the
held latent, the last step's after the run. The sculpting task holds its certain tokens this way.

    method.warm_start["hold"] = {"latent": held, "mask": mask[None, :, None], "t0": 1.0}

The stage 1 pose can be pulled toward a previous latent, which is what the sculpting task's guidance
runs on (Grasp in Gaussians, Aytekin et al. 2026). While `pose_guidance` holds a `strength` and a
`latent` of chosen groups, every step's velocity of those groups becomes
`v - strength (x_t - latent)`, the pull growing with the distance from the latent. It acts on the
velocity after classifier free guidance, which is the same as on both of its passes, and a hold or a
RePaint steer of the same group overrides it. `None` gives the normal run.

    method.pose_guidance = {"strength": 0.1, "latent": {"translation": previous}}

Stage 2 cells can be held the same way. While `slat_hold` holds stage 2 `coords` and their
`feats`, as `self.slat` keeps them, every cell of the frame at one of those grid positions lands
on `(1 - t) noise + t feats` at every step, the other cells left to the model. `None` gives the
normal run. The sculpting task holds its certain cells this way.

    method.slat_hold = {"coords": coords[held], "feats": feats[held]}

A `gate` of `after` and `times` holds each cell only while t is below its own time: once the step
at `after` has run, `times(coords)` returns one hold time per cell of the frame, and the cells
start being held from there. The sculpting task reads the stage 2 probe this way.

    method.slat_hold = {"coords": coords, "feats": feats, "gate": {"after": 0.08, "times": times}}

## Configuration

Four keys, three of them mapping to one upstream call.

| key | what it does |
|---|---|
| `pipeline` | the checkpoint config to read, `submodules/sam-3d-objects/checkpoints/hf/pipeline.yaml` |
| `overrides` | merged onto that config before the pipeline is built, so `device`, `rendering_engine`, `compile_model`, step counts and every other constructor key are reachable |
| `run` | the arguments the pipeline's `run` call gets, including `seed` and the postprocess switches |
| `attention_stage1` | which stage 1 cross attention to keep, same `blocks` and `times`. Its queries are the 4096 shape tokens of the 16^3 grid and the four pose tokens |
| `attention_stage2` | which stage 2 cross attention to keep, `blocks` the layers and `times` the flow times the latent is re noised to. Remove the block and a run behaves as it did before |

`run` is the only place a seed is set in the project. A sweep changes that one key.

## What comes back

`predict_object` and `predict_structure` return `None` for a frame that carries no rgb, no mask or
a mask with nothing in it, since MoGe has no points to scale. The per frame runner counts such a
frame under `n_skipped` and moves to the next one.

A dict per frame. Pose is `rotation` as a quaternion `(1,4)`, `translation` `(1,3)` and `scale`
`(1,3)`, whose three components are identical. Geometry is `coords` and `coords_original` as sparse
voxel lists, plus `mesh`, `glb`, `gs` and `gaussian`. Conditioning is `pointmap` and
`pointmap_colors`, produced by MoGe whenever the caller passes no pointmap of its own.

`intrinsics` is added by the wrapper, a `(3,3)` normalised matrix. MoGe estimates the camera of every
frame inside the pipeline and the pipeline's `run` does not return it, so `load` wraps
`compute_pointmap` and keeps what it already computes. Normalised means the focal is a fraction of the image, so pixels are `fx * width` and
`fy * height`, and the principal point is fixed at the image centre.

`latent_stage1` and `latent_stage2` are added by the wrapper, the latents the frame generated, which
the pipeline's `run` does not return. `latent_stage1` is a dict by group, `shape` the 4096 shape
tokens of the 16^3 grid in raster order and the four pose groups. `latent_stage2` holds `feats`, one
row per voxel, and `coords`, its batch index and cell.

`condition_input` is added by the wrapper, the condition the frame was read with, the dict the
pipeline builds before stage 1: `image`, `mask` and `pointmap` cropped around the object, `rgb_image`,
`rgb_image_mask` and `rgb_pointmap` as the full frame, each 518 by 518, and the pointmap's scale and
shift. Stage 2 reads the same photo and mask entries.

`predict_structure` runs the pipeline with `stage1_only` and returns the pose, `coords`,
`coords_original`, `intrinsics`, `pointmap_norm`, `latent_stage1` and `condition_input`. `predict_from_structure` skips
MoGe and stage 1 and runs stage 2, decode and postprocess over the voxels it is given. It returns
`mesh`, `glb`, `gs` and `gaussian` with the `coords` it used, `latent_stage2` and `condition_input`, and no pose. Its arguments are `run` over the pipeline's
own defaults, and the seed is set right before stage 2.

## What one object costs

| | |
|---|---|
| model load | 20.6 s warm, 365 s the first time, with `compile_model: false` |
| inference | 9.5 s a frame |
| peak VRAM | 18.73 GB allocated, 23.06 GB reserved |
| splat | 21.5 MB a frame |

Each of the two costs one extra forward pass of its own stage per entry in `times`, and every layer
in `blocks` is kept inside that pass, so `times` sets the compute and `blocks` is close to free.
The seed is `run.seed`.

Nothing is reduced. What a block cross attends is kept as it is, so the views rebuild the softmax
themselves and the 16 attention heads stay reachable. `lib/attention.py` does the rebuilding, and
`tests/test_attention.py` pins it against a real module without a checkpoint or a gpu.

When it is set, `predict_object` and `predict_from_structure` return `attention_stage2` beside the
rest:

| key | content |
|---|---|
| `inputs` | what each layer cross attends, keyed `b<block>_t<time>`, `(T, 1024)` in float16 |
| `context` | the condition tokens, `(5496, 1024)`, one for the frame |
| `coords` | `(T, 4)`, a batch index then the cell each row belongs to |
| `weights` | the `to_q` and `to_kv` of every kept layer |
| `layout` | where each condition stream sits in the 5496 columns |

`attention_stage1` has the same shape, keyed `shape.b<block>_t<time>` and `pose.b<block>_t<time>`,
with a `(7528, 1024)` context, no `coords`, and a `pose_tokens` list naming the four pose queries.
Its layout carries two condition streams the stage 2 one does not, `pointmap` and `rgb_pointmap`.

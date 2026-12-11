# Visibility Capture Task

## Context
The visibility probe looks for where inside SAM3D visibility is held, at every block, flow time and stage. This task collects what the probe reads: for picked tokens of every frame, the state each token carries into the cross attention, at every block and time of both stages. The probe later rebuilds what the token reads from the image and where it looks from these states, the image tokens and the model's own weights.

## Method

1. Read a per frame run that saved its latents and its condition input, the photo, mask and pointmap the frame was read with
2. Pick tokens per stage and frame: stage 1 tokens on the 16^3 grid, stage 2 queries on the 32^3 grid, either at random or balanced over pure seen, mixed and pure hidden tokens from a labeling run of the same per frame run, or the picks of an earlier capture run (`picks_from`), or every occupied token (`dense`)
3. Keep the picked tokens' state at every block, from one of two passes (`features`):
   - **capture:** for every flow time and stage, noise the saved latent to that time and run one pass of the model with the frame's condition
   - **sampling:** run SAM3D's normal reconstruction of the frame again with the recorded seed and keep the state at chosen steps of its own sampling, from the conditional pass of each step. Stage 1 samples 25 steps with `rescale_t` 3, stage 2 25 even steps, so a step's flow time comes from the stage's schedule. The cells the run regenerates are compared with the recorded run's per frame

When balanced, only the frames the labeling run labeled are captured. A token is pure seen when every labelled cell in it is seen, pure hidden when none is, and mixed otherwise. Tokens with only unknown cells are not picked. When a class is short, the other classes fill the picks.

The noise of the pass and the pick both come from `methods.sam3d.run.seed`. In the sampling pass the same seed reproduces the recorded run, so the labels of the recorded run apply to the regenerated cells.

## Code
- `src/lib/sam3d.py`: `capture_stage1()` and `capture_stage2()`, the attention capture, with `rows` and `cells` keeping only the picked tokens. `SamplingCapture` keeps the queries during the normal sampling, `step_times()` gives a stage's step flow times.
- `src/tasks/visibility_capture.py`: the task, registered as `visibility_capture`. It reads the run, picks the tokens and captures every frame.
- `config/tasks/visibility_capture.yaml`: `run` and `sequence` name the per frame run, which must have saved latents and `condition_input`. `label_mode` is `random` or `balanced`, `label_run` the labeling run read when balanced, `tokens` the picks per stage and frame. The blocks and times come from `methods.sam3d.attention_stage1` and `attention_stage2`, every block at the times set in the task config. `features` picks the pass, `sampling.stage1` and `sampling.stage2` the blocks and step indices of the sampling pass, `picks_from` and `dense` the tokens.

```
sam3dv infer -c tasks/visibility_capture --set 'tasks.visibility_capture.run="<run>"' --set 'tasks.visibility_capture.label_run="<labeling run>"'
```

## Output

One file per frame under `<out_dir>/<run_id>/<category>/<sequence>/<frame>.npz`:

**stage1_tokens:** the picked stage 1 tokens, raster indices on 16^3
**stage2_tokens**, **stage2_coords:** the picked stage 2 queries, raster indices on 32^3 and their cells
**stage1_shape.b\<block\>_t\<time\>:** the picked tokens' state at that block and time, 1024 numbers each
**stage1_pose.b\<block\>_t\<time\>:** the four pose tokens' state
**stage2_b\<block\>_t\<time\>:** the picked stage 2 queries' state

In the sampling pass `<time>` is the step's flow time rounded to three decimals, and the pose tokens are not kept.

The record under `<dataset.root_dir>/eval/visibility_capture/` holds the run, the label mode and run, the pass, `picks_from` and `dense`, the block and time grid per stage, the stream layout of the image tokens per stage, and per frame, when balanced, how many tokens of each class the frame had and how many were picked, and in the sampling pass the recorded, regenerated and shared cell counts.

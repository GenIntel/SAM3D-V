# Visibility Features Task

## Context
The visibility selection trains probes that read every block, flow time and readout of a stage at once. Rebuilding what each token reads and where it looks for every probe would repeat the most expensive step of the visibility probe many times, so this task does it once and writes the numbers to disk.

## Method

1. Read visibility capture runs, one per sequence, and the fitted and own pose labeling runs of the same per frame runs, as the visibility probe does. Only the frames the fitted labeling keeps are used
2. For every captured token, keep its frame, grid position, and per label variant its share of seen cells and whether it is pure seen, pure hidden or neither
3. For every frame and stage, rebuild the image tokens once from the saved condition input, then at every block and flow time compute the token's state, read and look exactly as the visibility probe does, with the same projection of the state and the read
4. Write one half precision array per stage and readout, shaped places by tokens by numbers, where a place is one block at one flow time, flow time major, over that stage's own block and time grid

## Code
- `src/tasks/visibility_features.py`: the task, registered as `visibility_features`.
- `src/tasks/visibility_probe.py`: `probe_frames()`, `token_targets()`, `image_tokens()`, `cross_attention()` and `projections()`, shared with the visibility probe.
- `config/tasks/visibility_features.yaml`: `captures` the capture runs, `dims` the projection size, `readouts` the readouts written (state alone skips rebuilding the image tokens), `out_dir` where the arrays go.

```
sam3dv infer -c tasks/visibility_features --set 'tasks.visibility_features.captures=[<run>, <run>]'
```

## Output

Under `<out_dir>/<run_id>/`:

    frames.json                     per frame: sequence, category, frame, the fitted labeling's fit change and VSD, and both label variants' poses
    stage<stage>/tokens.npz         per token: frame, token, position, share_<variant>, pure_<variant>
    stage<stage>/state.npy          places by tokens by dims
    stage<stage>/read.npy           places by tokens by dims
    stage<stage>/look.npy           places by tokens by heads times streams times seven

The record under `<dataset.root_dir>/eval/visibility_features/` holds the captures, the block and time grid and place order per stage, the widths per stage and readout, the token and frame counts, and `out_dir`.

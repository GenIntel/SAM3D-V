# Visibility Dense Task

## Context
The visibility selection finds the few places, a block at a flow time and a readout, where SAM3D holds visibility. The dense probe uses those places to predict visibility for every token of a frame: every occupied stage 1 token on the 16^3 grid and every stage 2 cell on the 32^3 grid. Its features come from a dense sampling capture, the queries SAM3D computes anyway while it samples, so a prediction needs no extra pass of the model.

## Method

1. Read a visibility features run made over dense sampling captures and the chosen groups per stage, each a block, a flow time on that stage's step grid and a readout
2. Split the sequences into a fold as the visibility selection does, and standardise the chosen groups on the training frames
3. Score the controls on the test sequences: grid position, the own pose ray cast, and an MLP on position and SAM3D's own pose
4. Train every head of the ladder per stage on the share of seen cells, with AdamW, keeping the epoch with the lowest validation loss:
   - **linear:** one linear score per token from its groups and, with `head.position`, its grid position
   - **mlp:** the same through a small MLP
   - **context:** a transformer over all tokens of a frame, each given its groups and, with `head.position`, its grid position, so a token sees what lies around it
   - **joint:** for stage 2, the context head with every cell also given its parent stage 1 token's groups and score from the stage 1 head named by `parent_head`
5. Score every head on the test sequences over all their tokens: AUC on pure seen against pure hidden with its spread over a bootstrap of the test sequences, average precision, Spearman correlation on mixed tokens and the calibration error after a temperature fitted on the validation sequences, and the AUC difference against the first head and against the own pose ray cast over paired bootstrap draws

## Code
- `src/lib/visibility_dense.py`: `Frames` the standardised groups of every token and the padded frame batches, `TokenHead` and `ContextHead` the heads, `build()`, `fit()` and `predict()`, `parents()` the stage 1 parent of every stage 2 cell.
- `src/tasks/visibility_dense.py`: the task, registered as `visibility_dense`.
- `config/tasks/visibility_dense.yaml`: `save` writes every trained head for the online visibility head, `features` the features run, `groups` the chosen groups per stage, `heads` the ladder, `parent_head`, `folds`, `fold` and `validation` the split, `head` the head sizes and training, `control` the pose control.

```
sam3dv infer -c tasks/visibility_dense --set 'tasks.visibility_dense.features="<run>"'
```

## Output

The record under `<dataset.root_dir>/eval/visibility_dense/` holds the features run, the label variant, the fold, the chosen groups, the heads and their settings, the token counts per split, the controls' scores per stage, and per stage and head the test scores, the training history and the paired differences.

Under `<out_dir>/<run_id>/`: `dense_auc.png`, the test AUC of every head and control per stage, `stage<stage>_<head>.npy`, the test logits of every head in test frame order, and with `save` `stage<stage>_<head>.pt`, every trained head with its groups, standardisation and temperature.

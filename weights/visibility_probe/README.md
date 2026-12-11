# Visibility probe weights

The two heads SAM 3D-V reads visibility with, as used for every result of the paper. Both are the
transformer (`context`) head, trained on the pseudo labels of the Digital Twin Catalog.

| File | Reads | Predicts |
|---|---|---|
| `stage1_context.pt` | stage 1 state, blocks 5 and 6 at sampling steps 14 and 16 | visibility of each of the 16³ shape tokens |
| `stage2_context.pt` | stage 2 state, blocks 5, 7 and 11 at sampling steps 1 and 2 | visibility of each occupied cell of the 32³ grid |

Each file is a dictionary: the head's `state_dict`, its settings (`kind`, `head`, `width`,
`parent_width`), the places it reads (`groups`, as block, flow time, readout), the standardisation
of its input (`mean`, `std`) and its calibration `temperature`.

## Use with SAM 3D-V

This folder is the default of `tasks.sculpting.seen.probe.heads` and of `HEADS` in
`scripts/run_scaleup.sh`, so nothing has to be set:

```bash
sam3dv infer -c tasks/sculpting --set 'tasks.sculpting.sequence="<sequence>"' \
    --set 'tasks.sculpting.raw_run="<per frame run>"'
```

The heads read the token states through a fixed random projection to 512 numbers, drawn from
`methods.sam3d.run.seed`. They were trained with the default seed 42 and need it unchanged.

## Load a head yourself

```python
import sys

import torch

sys.path.insert(0, "src")
from lib import visibility_dense as vd

saved = torch.load("weights/visibility_probe/stage1_context.pt", map_location="cpu", weights_only=True)
model = vd.build(saved["kind"], saved["width"], saved["head"], saved["parent_width"])
model.load_state_dict(saved["state_dict"])
model.eval()
```

`tasks/visibility_online.py` (`VisibilityHead`) shows the full path from SAM 3D's sampling pass to
a probability per token: capture the states at `saved["groups"]`, project, standardise with
`mean` and `std`, run the head, divide the logit by `temperature`.

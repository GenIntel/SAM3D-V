# Project repository structure

`src/` is the import root, not a package, so modules import flatly
(`from core.registry import Registry`). The framework is specified in `ARCHITECTURE.md`.

```
├── config/                    # configs compose through a defaults list
│   ├── datasets/              # where the data is, how each preprocessing stage runs
│   ├── methods/sam3d.yaml     # every SAM 3D key, reachable without the submodule
│   └── tasks/                 # what sam3dv infer and sam3dv results run, one yaml per task
├── src/
│   ├── cli.py                 # the only CLI aware module, console script sam3dv
│   ├── declarations.py        # the modality declaration, read before any plugin
│   ├── core/                  # contracts and registries
│   ├── lib/                   # pure helpers: geometry, flip detection, metrics, probe heads
│   ├── dataset/               # the dataset shapes
│   ├── preprocess/            # one stage per modality, for CO3D, DTC and own videos
│   ├── methods/sam3d.py       # the SAM 3D wrapper with warm start, token hold and captures
│   ├── tasks/                 # per frame SAM 3D, labels, probe, warm start, SAM 3D-V, baselines
│   └── reporters/             # consistency and accuracy tables
├── scripts/                   # launchers and table scripts
├── tools/                     # standalone tools run in another method's env
├── tests/
├── docs/
│   ├── setup/                 # install and download
│   └── core/                  # one doc per component
└── submodules/                # SAM 3D, SAM 3, MV-SAM3D, Depth Anything 3
```

`data/`, `outputs/`, `checkpoints/` and `logs/` are created or linked locally and not tracked.

## The dataset root

A dataset config names two directories. `raw_dir` is what the downloader wrote and is never
modified. `root_dir` is built from it by the preprocessing stages, and everything else reads only
from there. Every task writes its record and files under `<root_dir>/eval/<task>/`.

```
data/co3d_prep/
├── meta/sequences/<subset>/<category>/<sequence>.yaml            source of truth
├── meta/sequences_processed/<subset>/<category>/<sequence>.yaml  + modality records
├── rgb/<subset>/<category>/<sequence>/<frame>.jpg
├── mask/<subset>/gt/<category>/<sequence>/<frame>.png
├── depth/<subset>/gt/<category>/<sequence>/<frame>.npy
├── point_cloud/<subset>/<category>/<sequence>.ply
└── eval/<task>/<task>.<subset>.<run_id>.json                     one record per run
```

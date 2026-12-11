# SAM 3D-V Installation

Installation/Setup instructions for the SAM 3D-V project. 

## 1. Environment
Pull submodule, see section 1 and 2 in [sam3d-install.md](./sam3d-install.md)

Create conda environment

```bash
conda env create -f submodules/sam-3d-objects/environments/default.yml -n sam3dv
conda activate sam3dv
pip install -e ".[mesh,report]"
```

Link the weights folder into the repo:

```bash
ln -s <weights folder> checkpoints
```

Install SAM3D into the same environment, see section 4 in [sam3d-install.md](./sam3d-install.md).

The MV-SAM3D and Stream3D baselines read Depth Anything 3, installed with `--no-deps` so the
torch 2.5.1 build SAM3D needs stays:

```bash
git submodule update --init submodules/Depth-Anything-3 submodules/mv-sam3d
pip install --no-deps -e submodules/Depth-Anything-3
```

Check the install:

```bash
sam3dv doctor            # every plugin module reports ok
sam3dv list-modalities   # rgb, mask, depth, point_cloud
pytest
```

## 2. Data

Download the raw dataset, see [co3d-download.md](./co3d-download.md), then build the
preprocessed root everything else reads from:

```bash
sam3dv preprocess -c datasets/co3d -m meta -s train -s test
sam3dv preprocess -c datasets/co3d -s train -s test
sam3dv data validate -c datasets/co3d
```

The stages are idempotent, so a second run does nothing and an interrupted one resumes.
Add `--start` and `--end` to split the sequences of a run across cluster jobs.

Sequence names go in quotes inside a config file, yaml reads an unquoted one as an integer.

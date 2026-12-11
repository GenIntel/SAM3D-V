# SAM 3D Objects Installation

## 1. Request checkpoint access

The model weights are gated on Hugging Face.

1. Request access at https://huggingface.co/facebook/sam-3d-objects
2. Wait for the acceptance email
3. Generate an access token at https://huggingface.co/settings/tokens
3. Authenticate on the machine via runing `hf auth login`

## 2. Get the code (git submodule)

The code is public on [GitHub](https://github.com/facebookresearch/sam-3d-objects), no approval needed.

```bash
# add the submodule to repo
git submodule add https://github.com/facebookresearch/sam-3d-objects.git submodules/sam-3d-objects

# fetch it after cloning the project without submodules
git submodule update --init
```

The submodule lives at `submodules/sam-3d-objects/`.

## 3. Download checkpoints

Run inside `submodules/sam-3d-objects/`:

```bash
pip install 'huggingface-hub[cli]<1.0'

TAG=hf
hf download \
  --repo-type model \
  --local-dir checkpoints/${TAG}-download \
  --max-workers 1 \
  facebook/sam-3d-objects
mv checkpoints/${TAG}-download/checkpoints checkpoints/${TAG}
rm -rf checkpoints/${TAG}-download
```

The code expects the weights at `checkpoints/hf/pipeline.yaml` (relative to the submodule root).

## 4. Environment setup
Create conda environment if you don't have one yet:

```bash
conda env create -f submodules/sam-3d-objects/environments/default.yml -n sam3dv
```

Then install SAM3D into it, run inside `submodules/sam-3d-objects/`:

```bash
conda activate sam3dv

# pytorch and cuda dependencies
export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"

# core install
pip install -e '.[dev]'
./patching/hydra

# inference extras, built from source
pip install -e '.[p3d]'
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'
```

The environment file carries no PyTorch, it arrives with the pip extras. The hydra patch only runs
on hydra 1.3.2. The inference extras compile against the local GPU architecture.


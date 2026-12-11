# SAM3 Installation

SAM3 runs in its own `sam3` env, apart from `sam3dv`, and is used by `tools/mask_video.py`.

## 1. Request checkpoint access

1. Request access at https://huggingface.co/facebook/sam3
2. Authenticate on the machine via `hf auth login`

The weights download into the Hugging Face cache on the first run.

## 2. Get the code (git submodule)

```bash
git submodule update --init submodules/sam3
```

## 3. Create the env

```bash
conda create -n sam3 python=3.12
conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e submodules/sam3
pip install "setuptools<81" einops pycocotools psutil opencv-python matplotlib pyyaml
```

`setuptools<81` keeps `pkg_resources`, which SAM3 imports.

## 4. Check

```bash
python -c "from sam3.model.sam3_video_predictor import Sam3VideoPredictor; import torch; print(torch.cuda.is_available())"
```

## Use

```bash
python tools/mask_video.py data/videos/bear_h3_seed42.mp4
```

1. Enter the frame to label, draw a box in the window, press Enter, type the label. Spaces in a
   label become `_`, and every label is unique.
2. `n` boxes a new object, `s` saves.
3. `y` exports debug visuals as well, then SAM3 runs.

The tool writes prepared data directly, raw videos in `data/videos/`, results in
`data/videos_prep/`. Frames and masks are named by their video frame number.

```
data/videos_prep/
├── rgb/<video>/<frame>.png              every frame of the video
├── mask/<video>/<label>/<frame>.png     binary 0/255, one folder per object
├── meta/<video>.yaml                    video, fps, frame count, objects (id, label, frame, box)
└── debug/<video>/                       when asked, masks tinted, outlined and labeled
    ├── <frame>.png
    └── overlay.mp4
```

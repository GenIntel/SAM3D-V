# SAM 3D-Video

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](http://arxiv.org/abs/2612.12129)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://genintel.github.io/SAM3D-V)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey)](LICENSE)

Official implementation of "SAM 3D-Video: Temporally Coherent Online Object Reconstruction" (SAM 3D-V)

Artur Jesslen, Berke Ceylan, León Begiristain, Adam Kortylewski

**Keep what the video has seen. Generate only what it has not.**

SAM 3D-V turns the single-image generator SAM 3D into an online video model, with no fine-tuning and
no input beyond what SAM 3D already takes: an image, an object mask and a pointmap per frame.
It reads per-voxel visibility from SAM 3D's own latent tokens with a small probe, accumulates it
over the video, and holds the shape tokens the video has observed while the others are generated.

## Setup

See [docs/setup/sam3dv-install.md](docs/setup/sam3dv-install.md), then the data:
[CO3D](docs/setup/co3d-download.md) and the [Digital Twin Catalog](docs/setup/dtc-download.md).
Own videos are masked with SAM 3, see [docs/setup/sam3-install.md](docs/setup/sam3-install.md) and
`tools/mask_video.py`.

```bash
conda activate sam3dv
sam3dv preprocess -c datasets/co3d -m meta -s train -s test
sam3dv preprocess -c datasets/co3d -s train -s test
sam3dv doctor
```

Every command reads a config under `config/` and takes `--set key=value` overrides. The usage
lines at the top of each config give the overrides for DTC. Every run writes a record
`<dataset root>/eval/<task>/<task>.<subset>.<run_id>.json`, and later steps name the runs they read.

## 1. SAM 3D frame by frame

```bash
sam3dv infer -c tasks/sam3d_per_frame --set 'tasks.per_frame_reconstruction.sequence="<sequence>"'
```

Runs SAM 3D on every frame of a video and saves its voxels, mesh, pose and latents
([docs](docs/core/per_frame_runner.md)). `tasks/co3d_big_perframe` does the same over the 500
CO3D videos of the paper, listed in `config/datasets/co3d_big_set.yaml` and picked by
`scripts/co3d_select.py`.

## 2. Visibility annotation

```bash
sam3dv infer -c tasks/visibility_labeling   # pseudo labels on any video
sam3dv infer -c tasks/visibility_truth      # exact labels on the scanned objects of DTC
```

The pseudo labels fit SAM 3D's shape onto the frame's pointmap and ray cast it, with no manual
annotation ([docs](docs/core/visibility_labeling.md)). On DTC the true labels come from the scanned
mesh and the true camera ([docs](docs/core/visibility_truth.md)).

## 3. Visibility probe

```bash
sam3dv infer -c tasks/visibility_capture    # tokens of the sampling pass, one run per video
sam3dv infer -c tasks/visibility_features   # one feature cache over the capture runs
sam3dv infer -c tasks/visibility_dense --set tasks.visibility_dense.save=true
```

The configs hold the places the paper reads: stage 1 blocks 5 and 6 at steps 14 and 16, stage 2
blocks 5, 7 and 11 at steps 1 and 2. `visibility_dense` trains the linear and the transformer
(`context`) head per stage and, with `save`, writes `stage1_context.pt` and `stage2_context.pt`
under `outputs/visibility_dense/<run_id>/`, the heads SAM 3D-V reads
([docs](docs/core/visibility_dense.md)). The heads used in the paper are released under
[weights/visibility_probe](weights/visibility_probe/README.md) and are the default, so this step
can be skipped. `scripts/probe_table.py` scores the heads of both
datasets against the pseudo labels and the true visibility, the paper's probe table.

## 4. SAM 3D-V and the consistency tables

```bash
scripts/run_scaleup.sh co3d <sequence>
scripts/run_scaleup.sh dtc <sequence>
scripts/run_scaleup.sh co3d --tables
```

`HEADS=outputs/visibility_dense/<run_id>` in front of the command uses other heads than the
released ones.

Per video this runs SAM 3D per frame, the warm starts (pose only and shape only for the analysis
of what must be carried across frames, the full warm start as Lift4D's single view prior) and
SAM 3D-V (`tasks/sculpting`, [docs](docs/core/sculpting.md)), then measures them.
`--tables` writes the consistency tables over every finished video: consecutive voxel IoU,
texture PSNR and LPIPS of consecutive meshes, canonical flips and pose jumps, rotation change and
scale drift ([docs](docs/core/consistency_reporter.md), flip detection in
[docs/core/flip-detection-and-fix.md](docs/core/flip-detection-and-fix.md)).

SAM 3D-V alone on one video:

```bash
sam3dv infer -c tasks/sculpting --set 'tasks.sculpting.sequence="<sequence>"' \
    --set 'tasks.sculpting.raw_run="<per frame run>"'
```

## 5. Accuracy and the other methods

```bash
sam3dv infer -c tasks/mv_sam3d      # also lift4d, v2m4, stream3d, reconviagen
python scripts/accuracy_table.py config logs/scaleup/dtc [baseline run lists ...]
sam3dv results mv_sam3d -c _table
python scripts/accuracy_table.py frames logs/scaleup/dtc <video index> outputs/frames
python scripts/accuracy_table.py summary outputs/frames data/dtc_prep/eval/mv_sam3d/measure_cache_table
```

Each baseline task runs the method's own code on the same frames and masks
([docs](docs/core/baselines.md)). The reporter gives every object one rigid placement per video
onto the scanned geometry and measures the F-score at one cell, the Chamfer distance, and the
texture PSNR and LPIPS against the photographs. `frames` and `summary` give the mean and the
within-video deviation over every frame of the online methods.

The reporters fit the placements in worker processes. Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1` for `sam3dv results` and `scripts/accuracy_table.py`, as
`scripts/run_scaleup.sh` does for its own measurement; without it the workers stall.

## Layout

[docs/structure.md](docs/structure.md) describes the repository, `docs/core/` every component.

## License

This code is released under the [Creative Commons Attribution 4.0 International](LICENSE) license.
The models and code under `submodules/` and the baseline methods keep their own licenses.

## Citation

```bibtex
@article{jesslen2026sam3dv,
  title   = {SAM 3D-Video: Temporally Coherent Online Object Reconstruction},
  author  = {Jesslen, Artur and Ceylan, Berke and Begiristain, Le{\'o}n and Kortylewski, Adam},
  journal = {arXiv preprint arXiv:2612.12129},
  year    = {2026}
}
```

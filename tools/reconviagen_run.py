"""
Run ReconViaGen's refined reconstruction, app_fine.py's generate_and_extract_glb, without its UI.

The pipeline and MASt3R are built as app_fine.py builds them, every view is preprocessed as the
gallery upload does, and the reconstruction runs app_fine.py's own function on the settings file.
The coarse sparse structure, the refined cameras and the MASt3R match count of every registration
call, which the function keeps to itself, are caught on the way. A refinement that runs out of GPU
memory ends the run with an error instead of app_fine.py's fallback to the unrefined object, so a
larger GPU can run it. Runs in the reconviagen env with the working directory at its clone.
Written under <out>: <id>.glb and <id>.mp4 (its outputs), inputs/<i>.png (the preprocessed views),
coords.npy, cameras.npz and result.json.

    conda activate reconviagen
    cd <clone>; python -u <repo>/tools/reconviagen_run.py --code <clone> --images <dir> --out <dir>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

# every weight is in the cache, a run never asks the hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# ReconViaGen's weights, as app_fine.py loads them
PIPELINE = "Stable-X/trellis-vggt-v0-2"
MAST3R = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
# exit message of a refinement that ran out of GPU memory, the job retries on a larger GPU
OUT_OF_MEMORY = "RECONVIAGEN OUT OF MEMORY"
# app_fine.py's function arguments, in its order, between the images and the request
ARGUMENTS = (
    "seed",
    "ss_guidance_strength",
    "ss_sampling_steps",
    "ss_guidance_rescale",
    "ss_rescale_t",
    "slat_guidance_strength",
    "slat_sampling_steps",
    "slat_guidance_rescale",
    "slat_rescale_t",
    "multiimage_algo",
    "mesh_simplify",
    "texture_size",
    "refine",
    "ss_refine",
    "registration_num_frames",
    "trellis_stage1_lr",
    "trellis_stage1_start_t",
    "trellis_stage2_lr",
    "trellis_stage2_start_t",
    "low_vram",
)


# app_fine.py imported as a module, its globals set as its __main__ sets them
def _app(code):
    os.chdir(code)
    sys.path.insert(0, str(code))
    import app_fine
    import torch
    from trellis.pipelines import TrellisVGGTTo3DPipeline
    from wheels.mast3r.model import AsymmetricMASt3R

    pipeline = TrellisVGGTTo3DPipeline.from_pretrained(PIPELINE)
    pipeline._device = torch.device("cuda")
    pipeline.low_vram = True
    pipeline.birefnet_model.cuda()
    app_fine.pipeline = pipeline
    app_fine.mast3r_model = AsymmetricMASt3R.from_pretrained(MAST3R).eval()
    return app_fine, pipeline


# the coarse sparse structure and the refined cameras, kept as the pipeline hands them on
def _catch(pipeline, caught):
    run, run_refine = pipeline.run, pipeline.run_refine

    def caught_run(*args, **kwargs):
        outputs, coords, noise = run(*args, **kwargs)
        caught["coords"] = coords.detach().cpu().numpy()
        return outputs, coords, noise

    def caught_refine(*args, **kwargs):
        import torch

        caught["extrinsics"] = kwargs["extrinsics"].detach().cpu().numpy()
        caught["intrinsics"] = kwargs["intrinsics"].detach().cpu().numpy()
        try:
            outputs = run_refine(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            caught["out_of_memory"] = True
            raise
        caught["refined"] = True
        return outputs

    pipeline.run, pipeline.run_refine = caught_run, caught_refine


# the MASt3R match count of every registration call, in call order
def _count_matches(app, caught):
    match = app.fast_reciprocal_NNs

    def counted(*args, **kwargs):
        found = match(*args, **kwargs)
        caught["matches"].append(int(len(found[0])))
        return found

    app.fast_reciprocal_NNs = counted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    settings = json.loads(args.settings.read_text())
    paths = sorted(args.images.resolve().glob("*.png"), key=lambda p: int(p.stem))

    import torch

    app, pipeline = _app(args.code.resolve())
    caught = {"refined": False}
    _catch(pipeline, caught)
    caught["matches"] = []
    _count_matches(app, caught)

    # the views as the gallery upload preprocesses them
    started = time.time()
    views = app.preprocess_images([(Image.open(p), p.stem) for p in paths])
    for path, view in zip(paths, views):
        view.save(out / "inputs" / path.name)
    gallery = [(view, path.stem) for path, view in zip(paths, views)]

    torch.cuda.reset_peak_memory_stats()
    request = SimpleNamespace(session_hash=str(out))
    _, video, glb, _ = app.generate_and_extract_glb(
        gallery, *(settings[name] for name in ARGUMENTS), request
    )
    seconds = time.time() - started
    if caught.get("out_of_memory"):
        sys.exit(f"{OUT_OF_MEMORY}: refinement ran out of GPU memory")

    np.save(out / "coords.npy", caught["coords"])
    if caught["refined"]:
        np.savez(
            out / "cameras.npz",
            extrinsics=caught["extrinsics"],
            intrinsics=caught["intrinsics"],
            views=np.array([p.stem for p in paths]),
        )
    result = {
        "glb": Path(glb).name,
        "video": Path(video).name,
        "views": len(paths),
        "refined": caught["refined"],
        "matches": caught["matches"],
        "seconds": seconds,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        "gpu": torch.cuda.get_device_name(0),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

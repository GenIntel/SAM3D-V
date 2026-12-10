"""
Depth Anything 3 over a whole image folder, written as Stream3D reads it.

Runs DA3 once on every image of the folder in name order, the call DA3-Streaming makes for a
sequence that fits in one of its chunks, and writes what Stream3D's loader reads beside it:
results_output/frame_<i>.npz (depth, conf and intrinsics at the depth resolution, the processed
image) and camera_poses.txt (one camera to world 4x4 per line, row major).

    python tools/stream3d_da3.py --da3 <Depth-Anything-3 clone> --images <dir> --out <dir>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# DA3-Streaming's model
MODEL = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
# DA3-Streaming's reference view choice
REF_VIEW = "saddle_balanced"
# DA3-Streaming's confidence offset
CONF_OFFSET = 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--da3", required=True, type=Path, help="Depth-Anything-3 clone")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    sys.path.insert(0, str(args.da3 / "src"))
    from depth_anything_3.api import DepthAnything3

    paths = sorted(args.images.glob("*.png"))
    model = DepthAnything3.from_pretrained(args.model).to("cuda").eval()
    # bf16 on Ampere and newer as DA3-Streaming
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        prediction = model.inference([str(p) for p in paths], ref_view_strategy=REF_VIEW)

    # per frame depth and intrinsics
    results = args.out / "results_output"
    results.mkdir(parents=True, exist_ok=True)
    depth = np.asarray(prediction.depth, np.float32).reshape(
        len(paths), *prediction.depth.shape[-2:]
    )
    for index in range(len(paths)):
        np.savez_compressed(
            results / f"frame_{index}.npz",
            image=prediction.processed_images[index],
            depth=depth[index],
            conf=prediction.conf[index] - CONF_OFFSET,
            intrinsics=prediction.intrinsics[index],
        )

    # camera to world per frame
    lines = []
    for extrinsic in prediction.extrinsics:
        world_to_camera = np.eye(4)
        world_to_camera[:3, :] = extrinsic
        lines.append(" ".join(str(x) for x in np.linalg.inv(world_to_camera).reshape(-1)))
    (args.out / "camera_poses.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(paths)} frames, depth {depth.shape[1:]}, written to {args.out}")


if __name__ == "__main__":
    main()

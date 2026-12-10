"""
Mask the objects of a video with SAM3, from boxes drawn by hand on chosen frames.

Each object is boxed and labeled on a frame of choice, and SAM3 propagates every box over all
frames of the video. Frames are named by their video index.
Written under data/videos_prep/: rgb/<video>/<frame>.png, mask/<video>/<label>/<frame>.png
(binary, one folder per object), meta/<video>.yaml and, when asked, debug/<video>/ with every
frame's masks tinted, outlined and labeled, <frame>.png and overlay.mp4.

    conda activate sam3
    python tools/mask_video.py data/videos/bear_h3_seed42.mp4
"""

import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.widgets import RectangleSelector

PREP_ROOT = Path("data/videos_prep")
# mask value of object pixels
MASK_ON = 255
# picker window size in inches
FIGSIZE = (14, 9)
# overlay weight of the mask color
MASK_ALPHA = 0.5
# outline width in pixels
CONTOUR_WIDTH = 2
# label text size
FONT_SCALE = 0.6


# every frame of the video as rgb, and its fps
def read_video(path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, fps


# empty directory, created if missing
def fresh_dir(path):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


# write every frame
def save_frames(frames, rgb_dir):
    fresh_dir(rgb_dir)
    for index, frame in enumerate(frames):
        cv2.imwrite(str(rgb_dir / f"{index:05d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


# box drawn on the image, xywh in pixels
def draw_box(image, title):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.imshow(image)
    ax.set_title(f"{title}\ndraw a box, Enter to confirm, close to skip")
    ax.set_axis_off()
    box = {}

    def on_select(press, release):
        x0, x1 = sorted((press.xdata, release.xdata))
        y0, y1 = sorted((press.ydata, release.ydata))
        box["xywh"] = [round(x0), round(y0), round(x1 - x0), round(y1 - y0)]

    def on_key(event):
        if event.key == "enter" and box:
            plt.close(fig)

    fig.selector = RectangleSelector(ax, on_select, useblit=True, button=[1], interactive=True)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return box.get("xywh")


# label as a unique folder name
def ask_label(taken):
    while True:
        label = "_".join(input("Label: ").split())
        if label and label not in taken:
            return label
        print(f"Label '{label}' is empty or taken.")


# objects boxed and labeled one by one
def pick_objects(frames):
    objects = []
    last = len(frames) - 1
    while True:
        index = int(input(f"{len(frames)} frames in the video. Frame to label (0-{last}): "))
        if not 0 <= index <= last:
            print(f"Frame {index} is out of range.")
            continue
        box = draw_box(frames[index], f"frame {index}")
        if box is None:
            print("No box drawn, skipped.")
        else:
            label = ask_label({obj["label"] for obj in objects})
            objects.append(
                {"id": len(objects) + 1, "label": label, "frame": index, "box_xywh": box}
            )
            print(f"Added {label}, id {len(objects)}, box {box}")
        if input("[n] new object, [s] save and exit: ").strip().lower() == "s":
            return objects


# binary masks per object over all frames, propagated from its box
def segment(rgb_dir, objects, num_frames, height, width):
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor

    predictor = Sam3VideoPredictor()
    session = predictor.handle_request({"type": "start_session", "resource_path": str(rgb_dir)})
    session_id = session["session_id"]
    masks = {}

    for obj in objects:
        x, y, w, h = obj["box_xywh"]
        predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": obj["frame"],
                "text": obj["label"],
                "bounding_boxes": [[x / width, y / height, w / width, h / height]],
                "bounding_box_labels": [1],
            }
        )
        stream = predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "both",
                "start_frame_index": obj["frame"],
            }
        )
        obj_masks = np.zeros((num_frames, height, width), dtype=bool)
        for result in stream:
            outputs = result["outputs"]
            if outputs is None or len(outputs["out_binary_masks"]) == 0:
                continue
            obj_masks[result["frame_index"]] = outputs["out_binary_masks"].any(axis=0)
        masks[obj["label"]] = obj_masks
        predictor.handle_request({"type": "reset_session", "session_id": session_id})

    predictor.handle_request({"type": "close_session", "session_id": session_id})
    return masks


# write the binary masks, one folder per object
def save_masks(masks, mask_dir):
    fresh_dir(mask_dir)
    for label, obj_masks in masks.items():
        label_dir = mask_dir / label
        label_dir.mkdir()
        for index, mask in enumerate(obj_masks):
            cv2.imwrite(str(label_dir / f"{index:05d}.png"), mask.astype(np.uint8) * MASK_ON)


# write the video, frame count and objects
def save_meta(meta_path, video, fps, num_frames, objects):
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"video": str(video), "fps": fps, "num_frames": num_frames, "objects": objects}
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False, default_flow_style=None))


# frame with every mask tinted, outlined and labeled
def draw_debug(frame, frame_masks, colors):
    frame = frame.copy()
    for (label, mask), color in zip(frame_masks.items(), colors):
        if not mask.any():
            continue
        frame[mask] = ((1 - MASK_ALPHA) * frame[mask] + MASK_ALPHA * color).astype(np.uint8)
        color = color.tolist()
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(frame, contours, -1, color, CONTOUR_WIDTH)
        ys, xs = np.nonzero(mask)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(label, font, FONT_SCALE, CONTOUR_WIDTH)
        origin = (int(xs.mean()) - text_w // 2, int(ys.mean()) + text_h // 2)
        cv2.putText(frame, label, origin, font, FONT_SCALE, color, CONTOUR_WIDTH)
    return frame


# debug frames and their video
def save_debug(debug_dir, frames, masks, fps):
    fresh_dir(debug_dir)
    colors = (np.array(plt.get_cmap("tab10").colors) * 255).astype(np.uint8)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(debug_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    for index, frame in enumerate(frames):
        frame_masks = {label: obj_masks[index] for label, obj_masks in masks.items()}
        debug = cv2.cvtColor(draw_debug(frame, frame_masks, colors), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(debug_dir / f"{index:05d}.png"), debug)
        writer.write(debug)
    writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("video", type=Path)
    parser.add_argument("--out-dir", type=Path, default=PREP_ROOT)
    args = parser.parse_args()
    name = args.video.stem

    frames, fps = read_video(args.video)
    rgb_dir = args.out_dir / "rgb" / name
    save_frames(frames, rgb_dir)

    objects = pick_objects(frames)
    if not objects:
        print("No objects, nothing to segment.")
        return
    debug = input("Export debug visuals? [y/N]: ").strip().lower() == "y"

    height, width = frames[0].shape[:2]
    masks = segment(rgb_dir, objects, len(frames), height, width)
    save_masks(masks, args.out_dir / "mask" / name)
    save_meta(args.out_dir / "meta" / f"{name}.yaml", args.video, fps, len(frames), objects)
    debug_dir = args.out_dir / "debug" / name
    if debug:
        save_debug(debug_dir, frames, masks, fps)
    else:
        shutil.rmtree(debug_dir, ignore_errors=True)
    print(f"Saved {len(objects)} object(s) over {len(frames)} frames to {args.out_dir}")


if __name__ == "__main__":
    main()

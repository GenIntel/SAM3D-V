"""
Stream3D over one sequence.

Builds one object from a sequence's frames streamed in time order with Stream3D (Zhou et al.
2026), its own code run unchanged on the SAM3D weights: Depth Anything 3 gives every frame's depth
and intrinsics, the stream is cut into overlapping chunks, and at every chunk a one step warmup
scores each new frame per stage 1 token by its cross attention, a memory keeps every token's best
frames, and SAM3D runs on the frames the memory and a stage 2 warmup pick, fused per token by the
same evidence. Every chunk gives an object; the last chunk's, after the last frame, is the object.

Everything lands under <dataset.root_dir>/eval/stream3d/

    stream3d.<subset>.<run_id>.json            the record, the frames used and the object's pose
    stream3d.<subset>.<run_id>.config.yaml     the resolved config that produced it
    <run_id>/<sequence>/scene/<split>/         the stream, images/, masks/ and da3/
    <run_id>/<sequence>/stream3d/              Stream3D's own outputs, one folder per chunk
    <run_id>/<sequence>/chunks/<chunk>/        every chunk's object, as a per frame frame
    <run_id>/<sequence>/object/                the last chunk's object, as a per frame frame

    sam3dv infer -c tasks/stream3d
"""

import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from core.base_task import TASKS
from core.config_utils import section
from core.errors import ConfigError
from tasks.mv_sam3d import MVSAM3DTask

# folders of the stream Stream3D reads
IMAGES, MASKS, DA3 = "images", "masks", "da3"
# file of a chunk's selections
METADATA = "result_metadata.json"


# run one step, its output streamed
def _call(command, cwd, env=None):
    print("  $", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


# frame names of a list of chunk views
def _names(views, frames):
    return [frames[int(view["global_frame_index"])] for view in views]


# one chunk's frames and selections from its metadata
def _chunk(folder, frames):
    meta = json.loads((folder / METADATA).read_text())
    return {
        "chunk": folder.name,
        "frames": [frames[i] for i in meta["source_chunk"]["global_frame_indices"]],
        "stage1": _names(meta["view_condition_cache"]["stage1_selected_views"], frames),
        "stage2": _names(meta["stage2_view_selection"]["selected_views"], frames),
    }


@TASKS.register("stream3d")
class Stream3DTask(MVSAM3DTask):
    """One object from a sequence streamed through Stream3D."""

    # the stream written as Stream3D reads it, numbered in time order
    @staticmethod
    def _write_stream(frames, folder):
        (folder / IMAGES).mkdir(parents=True, exist_ok=True)
        (folder / MASKS).mkdir(exist_ok=True)
        for index, (_, rgba) in enumerate(frames):
            Image.fromarray(rgba[..., :3]).save(folder / IMAGES / f"{index:06d}.png")
            Image.fromarray(rgba[..., 3]).save(folder / MASKS / f"{index:06d}.png")

    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        sequence = str(options["sequence"])
        pipeline = Path(section(cfg, "methods", "sam3d")["pipeline"]).resolve()
        code = Path(options["code"]).resolve()

        frames = self._frames(cfg, subset, sequence)
        if len(frames) < options["chunk_size"]:
            raise ConfigError(f"{sequence!r} has {len(frames)} frames, fewer than one chunk")
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        work = (self.output_dir(cfg) / run_id / sequence).resolve()
        stream = work / "scene" / options["split"]
        print(f"{sequence}: {len(frames)} frames streamed, run {run_id}")

        # the stream and DA3's depth and cameras
        self._write_stream(frames, stream)
        da3_env = {**os.environ, "PYTHONPATH": str(Path(options["da3_deps"]).resolve())}
        da3 = [sys.executable, "-u", Path(options["da3_script"]).resolve()]
        da3 += ["--da3", Path(options["da3_code"]).resolve(), "--model", options["da3_model"]]
        da3 += ["--images", stream / IMAGES, "--out", stream / DA3]
        _call(da3, work, da3_env)

        # Stream3D with its released overrides, every chunk reconstructed
        env = {**os.environ, **options["env"], "PYTHONPATH": str(code / "_compat")}
        command = [sys.executable, "-u", "-m", "streaming.runner", "backend=sam3d"]
        command += [f"data.roots=[{work / 'scene'}]", f"data.render_split={options['split']}"]
        command += [f"data.image_dir_name={IMAGES}", f"data.mask_dir_name={MASKS}"]
        command += [f"data.da3_dir_name={DA3}", *options["overrides"]]
        command += [f"output_root={work / 'stream3d'}", f"model_config_path={pipeline}"]
        command += [f"chunk_size={options['chunk_size']}"]
        command += [f"chunk_overlap={options['chunk_overlap']}", "chunk_indices=[]"]
        command += [f"seed={options['seed']}", f"hydra.run.dir={work / 'hydra'}"]
        _call(command, code, env)

        # every chunk's object, the last one the object
        names = [name for name, _ in frames]
        chunks = []
        for folder in sorted((work / "stream3d" / "scene").glob("chunk_*")):
            chunk = _chunk(folder, names)
            pose = self._object(folder, work / "chunks" / folder.name)
            chunks.append({**chunk, **pose})
        last = chunks[-1]
        pose = self._object(work / "stream3d" / "scene" / last["chunk"], work / "object")
        payload = {
            "sequence": sequence,
            "results": [
                {
                    "method": self.name,
                    "frames": names,
                    "fused": [n for n in names if n in last["stage1"] or n in last["stage2"]],
                    "stage1": last["stage1"],
                    "stage2": last["stage2"],
                    "chunks": chunks,
                    "seed": options["seed"],
                    "outputs": str(Path("stream3d") / "scene" / last["chunk"]),
                    **pose,
                }
            ],
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return {"sequence": sequence, "run_id": run_id, "chunks": len(chunks)}

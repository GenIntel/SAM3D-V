"""
Feature cache of the visibility probe: every captured token's state, read and look at every block
and flow time of both stages, written once so probes over many places train from disk.

Reads visibility capture runs and their labelings as the visibility probe does, rebuilds each
frame's image tokens once per stage, and writes per stage one half precision array per readout,
shaped places by tokens by numbers, beside a table of the tokens and one of the frames. The state
and the read are projected exactly as in the visibility probe, so both see the same numbers.

    sam3dv infer -c tasks/visibility_features
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import visibility_probe as vp
from tasks.visibility_probe import (
    READOUTS,
    SIDES,
    VARIANTS,
    cross_attention,
    image_tokens,
    probe_frames,
    projections,
    token_targets,
)

# labeling row fields kept per frame
_ROW_FIELDS = ("frame", "fit_rotation_deg", "fit_scale", "fit_shift_cells", "vsd_before", "vsd")
# capture key prefix per stage
_PREFIX = {1: "stage1_shape.", 2: "stage2_"}


# token rows and frame table
def _tables(frames):
    tables = {stage: {"frame": [], "token": [], "position": []} for stage in SIDES}
    for stage in SIDES:
        tables[stage].update({f"{k}_{v}": [] for k in ("share", "pure") for v in VARIANTS})
    rows = []
    for i, frame in enumerate(frames):
        captured = np.load(frame["capture"])
        saved = {v: np.load(frame["labels"][v]) for v in VARIANTS}
        for stage, side in SIDES.items():
            tokens = captured[f"stage{stage}_tokens"]
            table = tables[stage]
            table["frame"].append(np.full(len(tokens), i))
            table["token"].append(tokens)
            table["position"].append(np.stack(np.unravel_index(tokens, (side,) * 3), 1) / side)
            for variant in VARIANTS:
                share, pure = token_targets(tokens, saved[variant], side)
                table[f"share_{variant}"].append(share)
                table[f"pure_{variant}"].append(pure)
        poses = {
            v: {k: saved[v][k].tolist() for k in ("rotation", "translation", "scale")}
            for v in VARIANTS
        }
        row = {k: frame["row"][k] for k in _ROW_FIELDS}
        rows.append({"sequence": frame["sequence"], "category": frame["category"], **row, **poses})
    tables = {s: {k: np.concatenate(v) for k, v in t.items()} for s, t in tables.items()}
    return tables, rows


@TASKS.register("visibility_features")
class VisibilityFeaturesTask(BaseTask):
    """Writes the state, read and look of every captured token at every place."""

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        dims = int(options["dims"])
        readouts = list(options["readouts"])
        if not set(readouts) <= set(READOUTS):
            raise ConfigError(f"readouts {readouts} are not all among {list(READOUTS)}")
        layout = Layout.from_config(cfg)

        # Get frames, grid and tables
        frames, grids = probe_frames(layout, subset, options["captures"], [])
        places = {
            stage: [(block, time) for time in grid["times"] for block in grid["blocks"]]
            for stage, grid in grids.items()
        }
        tables, rows = _tables(frames)

        # Load pipeline and projections
        method = self.resolve_methods(cfg, default=("sam3d",))[0]
        pipeline = method.load()
        projection = projections(pipeline, grids[1]["blocks"], dims, method.run_args["seed"])

        # Write tables
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_dir = Path(options["out_dir"]) / run_id
        for stage in SIDES:
            (out_dir / f"stage{stage}").mkdir(parents=True, exist_ok=True)
            np.savez(out_dir / f"stage{stage}" / "tokens.npz", **tables[stage])
        (out_dir / "frames.json").write_text(json.dumps(rows))

        # Write readouts frame by frame
        arrays = {stage: {} for stage in SIDES}
        start = {stage: 0 for stage in SIDES}
        attention = bool(set(readouts) - {"state"})
        for i, frame in enumerate(frames):
            captured = np.load(frame["capture"])
            # image tokens only for read and look
            if attention:
                saved = np.load(frame["condition"])
                condition = {name: torch.from_numpy(saved[name]).cuda() for name in saved.files}
            for stage in SIDES:
                count = int((tables[stage]["frame"] == i).sum())
                rows_of = slice(start[stage], start[stage] + count)
                with torch.no_grad():
                    if attention:
                        context, streams = image_tokens(pipeline, stage, condition)
                    for p, (block, time) in enumerate(places[stage]):
                        key = f"{_PREFIX[stage]}b{block}_t{time}"
                        query = torch.from_numpy(captured[key]).cuda().float()
                        values = {"state": query @ projection[stage]}
                        # read and look only when asked
                        if attention:
                            module = cross_attention(pipeline, stage, block)
                            read, look = vp.read_look(module, query, context, streams)
                            values.update(read=read @ projection[stage], look=look)
                        for name in readouts:
                            x = values[name].half().cpu().numpy()
                            if name not in arrays[stage]:
                                shape = (
                                    len(places[stage]),
                                    len(tables[stage]["frame"]),
                                    x.shape[1],
                                )
                                path = out_dir / f"stage{stage}" / f"{name}.npy"
                                arrays[stage][name] = np.lib.format.open_memmap(
                                    path, mode="w+", dtype=np.float16, shape=shape
                                )
                            arrays[stage][name][p, rows_of] = x
                start[stage] += count
            print(f"{i + 1}/{len(frames)} {frame['sequence']} {frame['row']['frame']}")
        for per_stage in arrays.values():
            for array in per_stage.values():
                array.flush()

        # Write the record
        widths = {s: {n: int(a.shape[2]) for n, a in arrays[s].items()} for s in SIDES}
        payload = {
            "captures": list(options["captures"]),
            "grids": {
                s: {"blocks": list(g["blocks"]), "times": list(g["times"])}
                for s, g in grids.items()
            },
            "places": {s: [list(p) for p in v] for s, v in places.items()},
            "dims": dims,
            "readouts": readouts,
            "widths": widths,
            "look": list(vp.LOOK),
            "tokens": {s: int(len(tables[s]["frame"])) for s in SIDES},
            "frames": len(frames),
            "out_dir": str(out_dir),
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, features in {out_dir}"

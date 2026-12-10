"""
Locating the record of a run.

A run id names one record, whatever task wrote it: <task>.<subset>.<run>.json under
<dataset.root_dir>/eval/<task>/, with its per frame files beside it under
<run>/<method>/<sequence>/.

    from lib.record import record_path, run_kind
    path = record_path(layout, subset, run)
    folder = path.parent / run / method / sequence
    kind = run_kind(payload)
"""

from core.errors import ConfigError


# the record of one run
def record_path(layout, subset, run):
    if not run:
        raise ConfigError("no run id, set run in the config")
    root = layout.root / layout.eval_dirname
    found = list(root.glob(f"*/*.{subset}.{run}.json"))
    if len(found) != 1:
        raise ConfigError(f"run {run!r} needs one record under {root}, found {len(found)}")
    return found[0]


# what kind of run a record holds, for the head title
def run_kind(payload):
    task = payload["task"]
    if task == "per_frame_reconstruction":
        return "per frame"
    elif task == "sculpting":
        return "sculpting"
    elif task == "warm_start":
        setting = payload["results"][0]["warm_start"]
        fix = ", flip fix" if setting["flip_fix"] else ""
        # name the carried groups
        groups = setting.get("groups")
        carried = ["latent"] if groups is None else []
        if groups and "shape" in groups:
            carried.append("shape")
        if groups and set(groups) - {"shape"}:
            carried.append("pose")
        sdedit = setting["mode"] == "sdedit" and "weight" in setting
        weight = f", weight {setting['weight']}" if sdedit else ""
        return f"warm start {' and '.join(carried)}, t0 {setting['t0']}{weight}{fix}"
    else:
        return f"unknown task {task!r}"

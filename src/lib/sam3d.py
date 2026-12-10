"""
Model side maths for the sam3d method, what the pipeline computes and does not hand back.

Both stages cross attend their own queries against the condition tokens. The fused kernel never
writes that softmax down, so the two tensors it eats are kept instead, with the layer's own
projections beside them. Rebuilding it is view time work, so no reduction is fixed by a run.

    from lib.sam3d import capture_stage1, capture_stage2
    kept2 = capture_stage2(pipeline, slat, blocks=[11], times=[0.75], seed=42)
    kept1 = capture_stage1(pipeline, ss, blocks=[11], times=[0.75], seed=42)
    picked1 = capture_stage1(pipeline, ss, blocks=[11], times=[0.75], seed=42, rows=rows)

Or keeps the queries of chosen blocks at chosen steps of the normal sampling, conditional pass only:

    hooks = SamplingCapture(pipeline, {1: {"blocks": [5], "steps": [19]}, 2: {...}})
    hooks.attach(rows={1: rows}, cells={2: cells})
    pipeline.run(...)
    kept = hooks.detach()
"""

import numpy as np
import torch

# flow time decimals in a kept name
_DECIMALS = 3
# largest gap between a step's flow time and the schedule
_TOLERANCE = 1e-4


# grid side and prefix count
def _segment(module):
    patch = getattr(module, "patch_size", None)
    if patch is None:
        patch = module.backbone.patch_embed.patch_size
        patch = patch[0] if isinstance(patch, (tuple, list)) else patch
    grid = module.input_size // patch
    prefix = 0
    if hasattr(module, "prenorm_features"):
        registers = getattr(module.backbone, "num_register_tokens", 0)
        prefix = 1 + registers if module.prenorm_features else 1
    return grid, prefix


def stream_layout(embedder):
    """Where every condition stream sits in the concatenated token sequence."""
    segments, start = [], 0
    for module, kwargs_info in embedder.embedder_list:
        grid, prefix = _segment(module)
        tokens = prefix + grid * grid
        for kwarg_name, _group in kwargs_info:
            segments.append(
                {
                    "name": kwarg_name,
                    "start": start,
                    "tokens": tokens,
                    "prefix": prefix,
                    "grid": grid,
                }
            )
            start += tokens
    return segments


# the layer's own query and key projections
def _weights(module, name):
    return {
        f"{name}.{part}.{key}": value.detach().cpu()
        for part in ("to_q", "to_kv")
        for key, value in getattr(module, part).state_dict().items()
    }


# keeps what a block cross attends
def _hook(store, name, rows=None, cells=None):
    def keep(module, inputs):
        if module.qk_rms_norm:
            raise ValueError("cross attention carries a qk norm, the recompute would be wrong")
        query, context = inputs[0], inputs[1]
        # a sparse query carries its cells
        if hasattr(query, "coords"):
            coords, query = query.coords, query.feats
            if cells is not None:
                match = (coords[None, :, 1:] == cells[:, None, :]).all(-1)
                if not match.any(-1).all():
                    raise ValueError("a picked cell is not among the stage 2 queries")
                found = match.float().argmax(-1)
                coords, query = coords[found], query[found]
            store.setdefault("coords", coords.detach().cpu())
        query = query[0] if query.dim() == 3 else query
        if rows is not None:
            query = query[rows]
        store.setdefault("context", (context[0] if context.dim() == 3 else context).detach().cpu())
        store.setdefault("weights", {}).update(_weights(module, name))
        store[name] = query.detach().to(torch.float16).cpu()

    return keep


def capture_stage2(pipeline, slat, blocks, times, seed, cells=None):
    """One extra conditional pass per flow time, with every named stage 2 block kept."""
    generator = pipeline.models["slat_generator"]
    backbone = generator.reverse_fn.backbone
    embedder = pipeline.condition_embedders["slat_condition_embedder"]
    device = slat["feats"].device

    # renormalise the latent
    clean = (slat["feats"] - pipeline.slat_mean.to(device)) / pipeline.slat_std.to(device)
    clean = clean[None]
    # noise from its own stream
    noise = torch.randn(
        clean.shape,
        generator=torch.Generator(device=device).manual_seed(int(seed)),
        device=device,
        dtype=clean.dtype,
    )

    args, kwargs = pipeline.get_condition_input(
        embedder, slat["input"], pipeline.slat_condition_input_mapping
    )
    args = args + (slat["coords"].cpu().numpy(),)

    names = [f"b{block}" for block in blocks]
    store, inputs, handles = {}, {}, []
    for block, name in zip(blocks, names):
        handles.append(
            backbone.blocks[block].cross_attn.register_forward_pre_hook(
                _hook(store, name, cells=cells)
            )
        )
    try:
        for time in times:
            noised = (1.0 - time) * noise + time * clean
            step = torch.tensor(float(time) * generator.time_scale, device=device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=pipeline.dtype):
                backbone(noised, step, *args, **kwargs)
            for name in names:
                inputs[f"{name}_t{time}"] = store.pop(name)
    finally:
        for handle in handles:
            handle.remove()

    return {
        "inputs": inputs,
        "context": store["context"],
        "coords": store["coords"],
        "weights": store["weights"],
        "layout": stream_layout(embedder),
    }


def capture_stage1(pipeline, ss, blocks, times, seed, rows=None):
    """One extra conditional pass per flow time, with the shape and pose cross attention kept."""
    generator = pipeline.models["ss_generator"]
    backbone = generator.reverse_fn.backbone
    embedder = pipeline.condition_embedders["ss_condition_embedder"]
    latents = ss["latents"]
    device = latents["shape"].device

    # the block's cross attention keys, the shape grid and the merged pose group
    shape, pose = backbone.latent_names
    groups = {"shape": shape, "pose": pose}

    # noise from its own stream
    stream = torch.Generator(device=device).manual_seed(int(seed))
    noise = {
        name: torch.randn(value.shape, generator=stream, device=device, dtype=value.dtype)
        for name, value in latents.items()
    }

    args, kwargs = pipeline.get_condition_input(
        embedder, ss["input"], pipeline.ss_condition_input_mapping
    )
    # the shortcut step
    kwargs["d"] = torch.zeros(1, device=device)

    names = [f"{group}.b{block}" for group in groups for block in blocks]
    store, inputs, handles = {}, {}, []
    for group, latent in groups.items():
        for block in blocks:
            module = backbone.blocks[block].cross_attn[latent]
            picked = rows if group == "shape" else None
            handles.append(
                module.register_forward_pre_hook(_hook(store, f"{group}.b{block}", rows=picked))
            )
    try:
        for time in times:
            noised = {name: (1.0 - time) * noise[name] + time * latents[name] for name in latents}
            step = torch.tensor([float(time) * generator.time_scale], device=device)
            with (
                torch.no_grad(),
                torch.autocast(device_type="cuda", dtype=pipeline.shape_model_dtype),
            ):
                backbone(noised, step, *args, **kwargs)
            for name in names:
                inputs[f"{name}_t{time}"] = store.pop(name)
    finally:
        for handle in handles:
            handle.remove()

    return {
        "inputs": inputs,
        "context": store["context"],
        "weights": store["weights"],
        "layout": stream_layout(embedder),
        "pose_tokens": list(backbone.latent_share_transformer[pose]),
    }


# the generator and its query side per stage
def _stage_parts(pipeline, stage):
    if stage == 1:
        generator = pipeline.models["ss_generator"]
        backbone = generator.reverse_fn.backbone
        return (
            generator,
            backbone,
            lambda block: backbone.blocks[block].cross_attn[backbone.latent_names[0]],
        )
    generator = pipeline.models["slat_generator"]
    backbone = generator.reverse_fn.backbone
    return generator, backbone, lambda block: backbone.blocks[block].cross_attn


def step_times(pipeline, stage):
    """Flow time at every sampling step of a stage, the times its velocity is evaluated at."""
    generator, _, _ = _stage_parts(pipeline, stage)
    if hasattr(generator, "_prepare_t_and_d"):
        times, _ = generator._prepare_t_and_d()
    else:
        times = generator._prepare_t()
    return np.asarray(times, dtype=np.float64)[:-1]


# a step's name inside a kept key
def step_name(time):
    return f"t{round(float(time), _DECIMALS)}"


class SamplingCapture:
    """Keeps chosen blocks' queries at chosen steps of the normal sampling, conditional pass only.

    Guidance runs the conditional pass first and the unconditional one after it within a step, so
    only the first backbone call of every step is kept. Stage 1 keeps the shape queries, by raster
    row on the 16^3 grid; stage 2 keeps the sparse queries, by cell on the 32^3 grid. A picked cell
    the run did not produce comes back as a row of nan.
    """

    def __init__(self, pipeline, grid):
        self.pipeline = pipeline
        self.grid = {int(stage): dict(args) for stage, args in grid.items() if args}
        self.handles, self.kept, self.state = [], {}, {}
        # wanted flow times, a shortened schedule keeps them
        self.wanted = {
            stage: [float(step_times(pipeline, stage)[s]) for s in args["steps"]]
            for stage, args in self.grid.items()
        }

    def attach(self, rows=None, cells=None):
        rows, cells = rows or {}, cells or {}
        self.kept = {stage: {} for stage in self.grid}
        for stage, args in self.grid.items():
            generator, backbone, attention = _stage_parts(self.pipeline, stage)
            times = step_times(self.pipeline, stage)
            state = self.state[stage] = {"step": None, "call": 0}
            wanted = set()
            for t in self.wanted[stage]:
                step = int(np.abs(times - t).argmin())
                if abs(times[step] - t) > _TOLERANCE:
                    raise ValueError(f"flow time {t} is not a step of this run's schedule")
                wanted.add(step)

            # the step a guidance call belongs to
            def start(module, inputs, times=times, state=state, scale=generator.time_scale):
                t = float(inputs[1].reshape(-1)[0]) / scale
                step = int(np.abs(times - t).argmin())
                if abs(times[step] - t) > _TOLERANCE:
                    raise ValueError(f"flow time {t} is not a step of the schedule")
                state["step"], state["call"] = step, 0

            # count backbone calls in a step
            def count(module, inputs, state=state):
                state["call"] += 1

            self.handles.append(generator.reverse_fn.register_forward_pre_hook(start))
            self.handles.append(backbone.register_forward_pre_hook(count))
            for block in args["blocks"]:
                keep = self._keeper(stage, block, times, wanted, rows.get(stage), cells.get(stage))
                self.handles.append(attention(block).register_forward_pre_hook(keep))

    # keeps one block's conditional queries at the wanted steps
    def _keeper(self, stage, block, times, wanted, rows, cells):
        state, kept = self.state[stage], self.kept[stage]

        def keep(module, inputs):
            if state["call"] != 1 or state["step"] not in wanted:
                return
            query = inputs[0]
            if hasattr(query, "coords"):
                coords, query = query.coords[:, 1:], query.feats
                if cells is not None:
                    match = (coords[None] == cells[:, None]).all(-1)
                    found = match.any(-1)
                    picked = torch.full(
                        (len(cells), query.shape[-1]), float("nan"), device=query.device
                    )
                    picked[found] = query[match.float().argmax(-1)[found]].float()
                    coords, query = cells, picked
                kept.setdefault("coords", coords.detach().cpu())
            query = query[0] if query.dim() == 3 else query
            if rows is not None:
                query = query[rows]
            name = f"b{block}_{step_name(times[state['step']])}"
            kept[name] = query.detach().to(torch.float16).cpu()

        return keep

    def detach(self):
        """The kept queries per stage, keyed b<block>_t<time>, and the step times kept."""
        for handle in self.handles:
            handle.remove()
        self.handles = []
        out = {}
        for stage in self.grid:
            out[stage] = {
                "inputs": {k: v for k, v in self.kept[stage].items() if k != "coords"},
                "coords": self.kept[stage].get("coords"),
                "times": [round(t, _DECIMALS) for t in self.wanted[stage]],
            }
        return out

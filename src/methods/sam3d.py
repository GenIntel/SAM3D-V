"""
The SAM3D method.

Builds the SAM3D inference pipeline with provided checkpoint and configuration.
Configurations controlled over config/methods/sam3d.yaml, with overrides on the submodule config.
It returns the reconstructed object from a single frame, plus the camera the pipeline estimated for
that frame and, when methods.sam3d.attention_stage1 or methods.sam3d.attention_stage2 is set, the
cross attention of that stage, and the stage 1 and stage 2 latents it generated. Stage 1 alone and
stage 2 over given voxels are reachable apart.
While frozen_shape holds a shape latent, stage 1 keeps that shape and generates only the pose.
While warm_start holds a previous latent, stage 1 starts from it, its chosen groups or all of it.
A warm start may also hold chosen shape tokens on given latents over the steps before its hold t0,
keeping each held token's distance from the model's own estimate.
While pose_guidance holds a strength and a previous latent of chosen groups, every stage 1 step
pulls those groups' velocity toward it by strength times their distance from it.
While slat_hold holds stage 2 cells with their features, stage 2 holds those cells on them over
every step, the other cells left to the model. With a gate, the hold starts at the gate's flow time
and each cell is held while t is below the time the gate returns for it.

    method = METHODS.from_config("sam3d", cfg)
    out = method.predict_object(sample)
    structure = method.predict_structure(sample)
    out = method.predict_from_structure(sample, structure["coords"])
"""

import inspect
import os
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from core.base_method import METHODS, BaseMethod
from core.errors import ConfigError
from lib.voxel import GRID
from methods.capabilities import ObjectCapability

# flow time match tolerance
_TIME_TOLERANCE = 1e-3


# held latent and token mask beside a tensor
def _placed(hold, like):
    return hold["latent"].to(like), hold["mask"].to(like.device)


# flat grid index of each stage 2 cell
def _cell_index(coords):
    c = torch.as_tensor(coords).long()
    return c[:, 1] * GRID * GRID + c[:, 2] * GRID + c[:, 3]


# given cell features on these coords, and where they exist
def _on_cells(given, coords):
    target = _cell_index(coords)
    source, order = torch.sort(_cell_index(given["coords"]).to(target.device))
    at = torch.searchsorted(source, target).clamp(max=len(source) - 1)
    found = source[at] == target
    given_feats = given["feats"].float().to(target.device)
    feats = torch.zeros(len(target), given_feats.shape[-1], device=target.device)
    feats[found] = given_feats[order[at[found]]]
    return feats[None], found[None, :, None]


@METHODS.register("sam3d")
class SAM3DMethod(BaseMethod, ObjectCapability):
    """One masked frame into one reconstructed object."""

    supported_tasks = (
        "per_frame_reconstruction",
        "warm_start",
        "visibility_capture",
        "visibility_probe",
        "visibility_features",
        "visibility_online",
        "sculpting",
    )
    required_modalities = ("rgb", "mask")

    def __init__(
        self,
        pipeline=None,
        overrides=None,
        run=None,
        attention_stage1=None,
        attention_stage2=None,
        **_ignored,
    ):
        if not pipeline:
            raise ConfigError("sam3d needs methods.sam3d.pipeline")
        self.pipeline_path = Path(pipeline)
        self.overrides = dict(overrides or {})
        self.run_args = dict(run or {})
        self.stage1_args = dict(attention_stage1 or {})
        self.stage2_args = dict(attention_stage2 or {})
        self.pose_decoder = ""
        self.pointmap = {}
        self.slat = {}
        self.ss = {}
        # frozen stage 1 shape latent
        self.frozen_shape = None
        # stage 1 start from a previous latent
        self.warm_start = None
        # stage 1 velocity pulled toward a previous latent
        self.pose_guidance = None
        # held tokens' distance from the model estimate
        self.hold_residual = None
        # stage 2 cells held on given features
        self.slat_hold = None
        self._pipeline = None

    # instantiates the pipeline on first call
    def load(self):
        if self._pipeline is not None:
            return self._pipeline
        if not self.pipeline_path.is_file():
            raise ConfigError(f"no pipeline config at {self.pipeline_path}")

        # set before the package is imported
        os.environ.setdefault("LIDRA_SKIP_INIT", "true")
        os.environ.setdefault("CUDA_HOME", os.environ.get("CONDA_PREFIX", ""))
        import sam3d_objects  # noqa: F401

        config = OmegaConf.load(self.pipeline_path)
        config.workspace_dir = str(self.pipeline_path.parent)
        config = OmegaConf.merge(config, OmegaConf.create(self.overrides))
        # name of the pose decoder
        self.pose_decoder = str(config.get("pose_decoder_name", ""))
        self._pipeline = instantiate(config)
        self._keep_pointmap(self._pipeline)
        self._keep_ss(self._pipeline)
        self._keep_slat(self._pipeline)
        self._freeze_shape(self._pipeline)
        self._guide_pose(self._pipeline)
        self._warm_start(self._pipeline)
        self._hold_cells(self._pipeline)
        return self._pipeline

    # keeps the pointmap and the camera the pipeline estimates per frame
    def _keep_pointmap(self, pipeline):
        estimate = pipeline.compute_pointmap

        def wrapped(image, pointmap=None):
            self.pointmap = estimate(image, pointmap)
            return self.pointmap

        pipeline.compute_pointmap = wrapped

    # keeps the stage 1 latents and their condition inputs
    def _keep_ss(self, pipeline):
        sample = pipeline.sample_sparse_structure
        names = pipeline.models["ss_generator"].reverse_fn.backbone.input_latent_mappings

        def wrapped(ss_input, **kwargs):
            out = sample(ss_input, **kwargs)
            self.ss = {"input": ss_input, "latents": {name: out[name] for name in names}}
            return out

        pipeline.sample_sparse_structure = wrapped

    # freezes the shape latent and zeroes its velocity
    def _freeze_shape(self, pipeline):
        generator = pipeline.models["ss_generator"]
        noise = generator._generate_noise
        dynamics = generator._generate_dynamics

        # start shape at frozen latent
        def start(x_shape, x_device):
            x_0 = noise(x_shape, x_device)
            if self.frozen_shape is not None:
                x_0["shape"] = self.frozen_shape.clone()
            return x_0

        # zero the shape velocity
        def velocity(x_t, *args, **kwargs):
            v = dynamics(x_t, *args, **kwargs)
            if self.frozen_shape is not None:
                v = {**v, "shape": torch.zeros_like(v["shape"])}
            return v

        generator._generate_noise = start
        generator._generate_dynamics = velocity

    # pulls chosen groups toward a previous latent
    def _guide_pose(self, pipeline):
        generator = pipeline.models["ss_generator"]
        dynamics = generator._generate_dynamics

        # velocity minus strength times distance
        def velocity(x_t, *args, **kwargs):
            v = dynamics(x_t, *args, **kwargs)
            guide = self.pose_guidance
            if guide is None:
                return v
            v = dict(v)
            for group, previous in guide["latent"].items():
                distance = x_t[group] - previous.to(x_t[group])
                v[group] = v[group] - guide["strength"] * distance.to(v[group].dtype)
            return v

        generator._generate_dynamics = velocity

    # starts stage 1 from a previous latent
    def _warm_start(self, pipeline):
        generator = pipeline.models["ss_generator"]
        schedule = generator._prepare_t_and_d
        noise = generator._generate_noise
        dynamics = generator._generate_dynamics
        kept = {}

        # time grid, from t0 for the whole latent
        def times(steps=None):
            t_seq, d = schedule(steps)
            warm = self.warm_start
            if warm is not None and warm["mode"] == "sdedit":
                t_seq = np.concatenate([[warm["t0"]], t_seq[t_seq > warm["t0"]]])
            kept["times"] = t_seq
            return t_seq, d

        # blend the previous latent into the start
        def start(x_shape, x_device):
            x_0 = noise(x_shape, x_device)
            warm = self.warm_start
            if warm is None:
                return x_0
            kept["noise"] = {group: x_0[group].clone() for group in x_0}
            hold = warm.get("hold")
            if warm["mode"] == "sdedit":
                weight = warm["weight"]
                for group, previous in warm["latent"].items():
                    x_0[group] = (1 - weight) * x_0[group] + weight * previous
                # held tokens start from their latent
                if hold is not None:
                    held, mask = _placed(hold, x_0["shape"])
                    aim = (1 - weight) * kept["noise"]["shape"] + weight * held
                    x_0["shape"] = torch.where(mask, aim, x_0["shape"])
            return x_0

        # steer the chosen groups and held tokens onto their noised latents
        def velocity(x_t, *args, **kwargs):
            v = dynamics(x_t, *args, **kwargs)
            warm = self.warm_start
            t = float(args[0])
            if warm is None:
                return v
            hold = warm.get("hold")
            holding = hold is not None and t < hold["t0"]
            repainting = warm["mode"] == "repaint" and t < warm["t0"]
            if not (holding or repainting):
                return v
            grid = kept["times"]
            t_next = float(grid[np.searchsorted(grid, t, side="right")])
            if holding:
                held, mask = _placed(hold, x_t["shape"])
                # model estimate against held latent
                estimate = x_t["shape"] + (1 - t) * v["shape"]
                self.hold_residual = (estimate - held).norm(dim=-1)[0].cpu().numpy()
            v = dict(v)
            if repainting:
                for group, previous in warm["latent"].items():
                    aim = (1 - t_next) * kept["noise"][group] + t_next * previous
                    v[group] = (aim - x_t[group]) / (t_next - t)
            if holding:
                aim = (1 - t_next) * kept["noise"]["shape"] + t_next * held
                steer = (aim - x_t["shape"]) / (t_next - t)
                v["shape"] = torch.where(mask, steer, v["shape"])
            return v

        generator._prepare_t_and_d = times
        generator._generate_noise = start
        generator._generate_dynamics = velocity

    # holds chosen stage 2 cells on given features
    def _hold_cells(self, pipeline):
        generator = pipeline.models["slat_generator"]
        schedule = generator._prepare_t
        noise = generator._generate_noise
        dynamics = generator._generate_dynamics
        sample = pipeline.sample_slat
        kept = {}

        # held features on this frame's cells, normalised
        def placed(slat_input, coords, **kwargs):
            kept.clear()
            if self.slat_hold is not None:
                mean = pipeline.slat_mean.to(coords.device)
                std = pipeline.slat_std.to(coords.device)
                feats, found = _on_cells(self.slat_hold, coords)
                kept["hold"] = ((feats - mean) / std, found)
                kept["coords"] = coords
            return sample(slat_input, coords, **kwargs)

        # keep the time grid
        def times(steps=None):
            kept["times"] = schedule(steps)
            return kept["times"]

        # keep the start noise
        def start(x_shape, x_device):
            kept["noise"] = noise(x_shape, x_device)
            return kept["noise"].clone()

        # held cells steered onto their noised features
        def velocity(x_t, t, *args, **kwargs):
            v = dynamics(x_t, t, *args, **kwargs)
            if "hold" not in kept:
                return v
            grid = kept["times"]
            step = int(torch.searchsorted(grid, torch.tensor(float(t)), right=True))
            t_now, t_next = float(t), float(grid[min(step, len(grid) - 1)])
            if t_next <= t_now:
                return v
            held, mask = kept["hold"]
            gate = self.slat_hold.get("gate")
            if gate is not None:
                # hold times once the gate's steps ran
                if "until" not in kept:
                    if t_now < gate["after"] - _TIME_TOLERANCE:
                        return v
                    until = gate["times"](kept["coords"])
                    kept["until"] = torch.as_tensor(until, dtype=x_t.dtype, device=x_t.device)
                mask = mask & (kept["until"].reshape(1, -1, 1) > t_now)
            aim = (1 - t_next) * kept["noise"] + t_next * held.to(x_t)
            return torch.where(mask, (aim - x_t) / (t_next - t_now), v)

        pipeline.sample_slat = placed
        generator._prepare_t = times
        generator._generate_noise = start
        generator._generate_dynamics = velocity

    # keeps the latent and its condition inputs
    def _keep_slat(self, pipeline):
        sample = pipeline.sample_slat

        def wrapped(slat_input, coords, **kwargs):
            latent = sample(slat_input, coords, **kwargs)
            self.slat = {"input": slat_input, "coords": coords, "feats": latent.feats}
            return latent

        pipeline.sample_slat = wrapped

    # writes the mask into the alpha channel, the form the pipeline reads
    @staticmethod
    def _rgba(rgb, mask):
        rgb = np.asarray(rgb, np.uint8)[..., :3]
        alpha = np.asarray(mask)
        alpha = (alpha[..., -1] if alpha.ndim == 3 else alpha) > 0
        return np.concatenate([rgb, alpha[..., None].astype(np.uint8) * 255], axis=-1)

    # what the pointmap streams were normalised by
    def _pointmap_norm(self):
        kept = self.ss.get("input") or {}
        return {
            name: np.asarray(kept[name].detach().cpu()).reshape(-1).tolist()
            for name in ("pointmap_scale", "pointmap_shift")
            if name in kept
        }

    # the latents this frame generated, by stage
    def _latents(self):
        latents = {}
        if self.ss:
            latents["latent_stage1"] = self.ss["latents"]
        if self.slat:
            latents["latent_stage2"] = {"coords": self.slat["coords"], "feats": self.slat["feats"]}
        return latents

    # the frame's condition input, stage 1's holds stage 2's
    def _condition(self):
        kept = self.ss or self.slat
        return {"condition_input": kept["input"]} if kept else {}

    def predict_object(self, sample):
        rgb, mask = sample.get("rgb"), sample.get("mask")
        if rgb is None or mask is None:
            return None
        rgba = self._rgba(rgb, mask)
        # skip a frame whose mask is empty
        if not rgba[..., 3].any():
            return None
        pipeline = self.load()
        self.pointmap, self.slat, self.ss = {}, {}, {}
        self.hold_residual = None
        # return the freed blocks to the driver
        torch.cuda.empty_cache()
        output = pipeline.run(rgba, None, **self.run_args)
        seed = self.run_args.get("seed", 0)
        extra = {
            "intrinsics": self.pointmap.get("intrinsics"),
            "pointmap_norm": self._pointmap_norm(),
            **self._latents(),
            **self._condition(),
        }
        if self.stage1_args and self.ss:
            from lib.sam3d import capture_stage1

            extra["attention_stage1"] = capture_stage1(
                pipeline, self.ss, seed=seed, **self.stage1_args
            )
        if self.stage2_args and self.slat:
            from lib.sam3d import capture_stage2

            extra["attention_stage2"] = capture_stage2(
                pipeline, self.slat, seed=seed, **self.stage2_args
            )
        return output | extra

    # stage 1 alone, the voxels and the pose
    def predict_structure(self, sample):
        rgb, mask = sample.get("rgb"), sample.get("mask")
        if rgb is None or mask is None:
            return None
        rgba = self._rgba(rgb, mask)
        # skip a frame whose mask is empty
        if not rgba[..., 3].any():
            return None
        pipeline = self.load()
        self.pointmap, self.ss = {}, {}
        torch.cuda.empty_cache()
        output = pipeline.run(rgba, None, **(self.run_args | {"stage1_only": True}))
        return output | {
            "intrinsics": self.pointmap.get("intrinsics"),
            "pointmap_norm": self._pointmap_norm(),
            **self._latents(),
            **self._condition(),
        }

    # stage 2 over given voxels, skipping MoGe and stage 1
    def predict_from_structure(self, sample, coords):
        rgb, mask = sample.get("rgb"), sample.get("mask")
        if rgb is None or mask is None:
            return None
        pipeline = self.load()
        self.slat = {}
        torch.cuda.empty_cache()
        # the run call's own defaults under the configured ones
        defaults = inspect.signature(pipeline.run).parameters
        args = {name: p.default for name, p in defaults.items()} | self.run_args
        coords = torch.as_tensor(np.asarray(coords), dtype=torch.int32, device=pipeline.device)
        with pipeline.device:
            slat_input = pipeline.preprocess_image(
                self._rgba(rgb, mask), pipeline.slat_preprocessor
            )
            if args["seed"] is not None:
                torch.manual_seed(args["seed"])
            slat = pipeline.sample_slat(
                slat_input,
                coords,
                inference_steps=args["stage2_inference_steps"],
                use_distillation=args["use_stage2_distillation"],
            )
            outputs = pipeline.decode_slat(slat, args["decode_formats"] or pipeline.decode_formats)
            outputs = pipeline.postprocess_slat_output(
                outputs,
                args["with_mesh_postprocess"],
                args["with_texture_baking"],
                args["use_vertex_color"],
            )
        extra = {"coords": coords, **self._latents(), **self._condition()}
        if self.stage2_args and self.slat:
            from lib.sam3d import capture_stage2

            extra["attention_stage2"] = capture_stage2(
                pipeline, self.slat, seed=self.run_args.get("seed", 0), **self.stage2_args
            )
        return outputs | extra

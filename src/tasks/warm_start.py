"""
Warm start over one sequence.

Runs SAM3D on every frame of a sequence, as the per frame runner does, and starts each later frame's
stage 1 from the previous frame's latent: the chosen groups steered onto it until t0 (RePaint form),
or blended into the start by a weight with the flow run from t0 (SDEdit form). With the flip fix
on, the previous rotation is the flip fixed one.

    Lugmayr et al. 2022, RePaint, arXiv:2201.09865, https://arxiv.org/abs/2201.09865
    Meng et al. 2022, SDEdit, arXiv:2108.01073, https://arxiv.org/abs/2108.01073

    sam3dv infer -c tasks/warm_start
"""

import torch

from core.base_task import TASKS
from core.config_utils import section
from lib.flip_refined import FlipRefined
from lib.pose import to_matrix
from tasks.per_frame_reconstruction import PerFrameReconstructionTask, _array


@TASKS.register("warm_start")
class WarmStartTask(PerFrameReconstructionTask):
    """One reconstruction per frame of a sequence, each started from the previous frame's latent."""

    # write the rotation as a normalized 6D token
    @staticmethod
    def _rotation_token(rotation, like):
        from sam3d_objects.pipeline.inference_utils import ROTATION_6D_MEAN, ROTATION_6D_STD

        matrix = torch.as_tensor(to_matrix(rotation)[0], dtype=torch.float32)
        # the decoder reads the first two columns
        six = torch.cat([matrix[:, 0], matrix[:, 1]])
        token = (six - ROTATION_6D_MEAN) / ROTATION_6D_STD
        return token.reshape(like.shape).to(like.device, like.dtype)

    # Fix the rotation of each output as it arrives
    def _on_output(self, output, sample):
        self.fixed_rotation = None
        if self.flip is None:
            return output
        frame = {
            **self._pose(output),
            **self._camera(output, sample),
            "cells": _array(output["coords_original"])[:, 1:],
            "mask": sample["mask"],
        }
        rotation, test = self.flip.fix_pose_flip(frame)
        self.sam3d_rotations.append(frame["rotation"])
        if test is not None and test["kept"] == "predicted":
            self.corrected += 1
            self.fixed_rotation = rotation
            output["rotation"] = rotation
        return output

    # this frame's latent of the groups, the rotation flip fixed
    def _carried(self, method, groups):
        latents = method.ss["latents"]
        latent = {group: latents[group].clone() for group in groups}
        if self.fixed_rotation is not None and "6drotation_normalized" in latent:
            latent["6drotation_normalized"] = self._rotation_token(
                self.fixed_rotation, latent["6drotation_normalized"]
            )
        return latent

    # Start the next frame from this frame's latent
    def _on_frame(self, method):
        method.warm_start = {
            "mode": self.mode,
            "t0": self.t0,
            "weight": self.weight,
            "latent": self._carried(method, self.groups),
        }

    # Release the start, keep SAM3D's rotations
    def _on_sequence(self, options, method, frames):
        method.warm_start = None
        setting = {
            "mode": self.mode,
            "t0": self.t0,
            "weight": self.weight,
            "groups": self.groups,
            "flip_fix": self.flip is not None,
        }
        if self.flip is not None:
            for frame, rotation in zip(frames, self.sam3d_rotations):
                frame["sam3d_rotation"] = rotation
            print(f"{len(frames)} frames, flip fix corrected {self.corrected}")
            # fresh fixer for the next method
            self.flip = FlipRefined(self.flip.strides)
            self.sam3d_rotations, self.corrected = [], 0
        return {"warm_start": setting}

    # Main run
    def run(self, cfg, **kwargs):
        options = section(cfg, "tasks", self.name)
        self.mode = options["mode"]
        self.t0 = float(options["t0"])
        self.weight = float(options["weight"])
        self.groups = list(options["groups"])
        self.flip, self.fixed_rotation = None, None
        if options.get("flip_fix"):
            strides = list(options["strides"]) if options.get("temporal_window") else [1]
            self.flip = FlipRefined(strides)
            self.sam3d_rotations, self.corrected = [], 0
        print(
            f"\nwarm start {self.mode}, t0 {self.t0}, weight {self.weight}, groups {self.groups}, "
            f"flip fix {'on' if self.flip else 'off'}"
        )
        return super().run(cfg, **kwargs)

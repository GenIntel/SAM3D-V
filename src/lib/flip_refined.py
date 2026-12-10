"""
Finds the frames of a streamed sequence whose pose flipped, and turns them back.

Math file for the flip_refined task, built on the Flip class of lib/flip.py. fix_pose_flip handles
one frame at a time in four steps:
1. Flip._allowance takes the outlier threshold from the residuals of the fixed rotations so far.
2. A jump is a frame whose rotation is beyond the allowance from both the rotation the chain's
   turn rate predicts and the previous fixed rotation.
3. _render_candidate_test places the running shape at SAM3D's rotation and at the motion predicted
   one, and keeps the one whose silhouette overlaps the frame's mask more. A tie keeps the predicted
   rotation.
4. A kept SAM3D rotation starts a new chain.

The running shape is the first frame's voxels. Only the rotation is fixed, translation and scale
stay SAM3D's.

Returns the fixed rotation as a quaternion in wxyz order, the order the record stores, and the
render test of a jump.
    from lib.flip_refined import FlipRefined
    flip = FlipRefined(strides=[1, 2, 4, 8])
    rotation, test = flip.fix_pose_flip(output)
"""

import numpy as np
from scipy.spatial.transform import Rotation

from lib.co3d import sample
from lib.flip import Flip
from lib.pose import to_matrix
from lib.voxel import GRID


class FlipRefined(Flip):
    """Online pose flip detection and fix, one frame at a time."""

    def __init__(self, strides):
        self.strides = list(strides)
        self.rotation = []
        self.residuals = []
        self.allowance = None
        self.min_count = max(self.strides) + 2
        self.chain_start = 0
        self.carried = None
        self.shape = None

    # ========================================= Helpers ========================================= #

    # Add the residuals of the frame, one per stride
    def _add_residuals(self, frame_idx):
        for stride in self.strides:
            # give space for the back window (frame_idx minus 1 minus stride)
            if frame_idx < stride + 1:
                continue
            velocity = self._velocity(list(range(frame_idx - 1 - stride, frame_idx)), stride)
            self.residuals.append(self._degrees(self._gap(frame_idx, velocity)))

    # Place the running shape in SAM3D's camera under one rotation
    def _place(self, rotation, output):
        scale = float(np.mean(output["scale"]))
        translation = np.asarray(output["translation"], np.float64).reshape(3)
        # p_cam = (p_local * s) @ M + t
        return (self.shape * scale) @ rotation.as_matrix() + translation

    # Project camera points to pixel rows and columns, x left and y up
    @staticmethod
    def _project(points, output):
        height, width = output["image_size"]
        intrinsics = np.asarray(output["intrinsics"], np.float64)
        fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
        cols = (cx - fx * points[:, 0] / points[:, 2]) * width
        rows = (cy - fy * points[:, 1] / points[:, 2]) * height
        return np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)

    # Mask IoU of the placed shape, on a grid where one cell covers one pixel
    def _mask_iou(self, placed, output):
        # object pixels, above half probability
        mask = output["mask"] > 127
        rows, cols = self._project(placed, output)
        # one cell's width in pixels at the shape's depth
        focal = float(output["intrinsics"][0][0]) * output["image_size"][1]
        cell_width = focal * float(np.mean(output["scale"])) / GRID / np.median(placed[:, 2])
        cell = max(1, int(cell_width))
        grid = (mask.shape[0] // cell, mask.shape[1] // cell)
        rows, cols = rows // cell, cols // cell
        inside = (rows >= 0) & (rows < grid[0]) & (cols >= 0) & (cols < grid[1])
        drawn = np.zeros(grid, bool)
        drawn[rows[inside], cols[inside]] = True
        target = sample(mask, grid)
        return float((drawn & target).sum() / (drawn | target).sum())

    # Score SAM3D's and the predicted rotation against the frame's mask
    def _render_candidate_test(self, frame_idx, predicted, output):
        rotation = self.rotation[frame_idx]  # SAM3D's rotation
        test = {
            "gap": self._degrees(self._gap(frame_idx, Rotation.identity())),
            "turn": self._degrees(rotation * predicted.inv()),
            "sam3d": self._mask_iou(self._place(rotation, output), output),
            "predicted": self._mask_iou(self._place(predicted, output), output),
        }
        # Keep SAM3D's rotation only if its IoU is higher
        # On a tie, keep the predicted rotation
        if test["sam3d"] > test["predicted"]:
            test["kept"] = "sam3d"
        else:
            test["kept"] = "predicted"  # flip fix
            rotation = predicted  # update rotation to predicted

        return rotation, test

    # =============================== Main task functions called ================================ #

    # Fix one frame's rotation against the fixed rotations so far
    def fix_pose_flip(self, output):
        """Fix the rotation of one frame, return it in wxyz order and the render test if run."""
        # Running shape from the first frame
        if self.shape is None:
            self.shape = (np.asarray(output["cells"], np.float64) + 0.5) / GRID - 0.5
        self.rotation.append(Rotation.from_matrix(to_matrix(output["rotation"])[0]))
        frame_idx = len(self.rotation) - 1

        test = None
        if frame_idx >= self.min_count:
            self.allowance = self._allowance(np.asarray(self.residuals))
            # Get velocities of the chain (stride)
            # If chain is too short use the last velocity
            chain = list(range(self.chain_start, frame_idx))
            velocities = self._velocities(chain) or [self.carried]
            self.carried = velocities[-1]

            # Calculate the gap between the predicted and the actual rotation
            gaps = [self._gap(frame_idx, v) for v in velocities]
            # Calculate default gap -> gap between current and previous frame
            default_gap = self._gap(frame_idx, Rotation.identity())

            # Jump = if chain max gap > allowance and previous frame gap > allowance
            max_gap = max(self._degrees(g) for g in gaps) > self.allowance
            previous_gap = self._degrees(default_gap) > self.allowance
            if max_gap and previous_gap:
                # predict the possible rotation from the chain's motion
                # expected_rotation = widest window velocity * previous fixed rotation
                predicted = velocities[-1] * self.rotation[frame_idx - 1]
                rotation, test = self._render_candidate_test(frame_idx, predicted, output)
                self.rotation[frame_idx] = rotation
                # Restart chain on kept SAM3D rotation
                if test["kept"] == "sam3d":
                    self.chain_start = frame_idx

        # measure residuals after fixing the rotation
        # prevents effect on jump allowance
        self._add_residuals(frame_idx)

        rotation = np.roll(self.rotation[frame_idx].as_quat(), 1).tolist()
        return rotation, test

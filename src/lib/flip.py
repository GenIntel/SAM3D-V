"""
Finds the frames of a recorded sequence whose pose or shape flipped, and turns them back.

Math file for the flip task in five steps:
1. detect_pose_flip cuts the rotations into chains where they jump, groups the chains into
   states and takes the state with the most frames as the dominant one.
2. predict_pose_fix_offset gives every chain outside the dominant state its rotation fix.
3. detect_shape_flip_in_pose decides per fixed chain whether the shape turned with the pose.
4. detect_shape_flip finds the dominant frames whose shape turned while the pose held.
5. fix_flip applies the rotation fixes and the shape turns.

measure_chamfer and measure_jitter score the sequence before and after the fix.

Optional: with ground truth camera rotations, a chain's offset is its mean world orientation
instead of the jumps summed across the cuts.

Returns the fixed rotations as quaternions in wxyz order, the order the record stores, and the
turn every shape needs.
    from lib.flip import Flip
    flip = Flip(rotations, strides=[1])
    flip = Flip(rotations, strides=[1], cameras=[camera["R"] for camera in cameras])
    flip = Flip(rotations, strides=[1], shapes=lambda frame: cells_of(frame))
    states, dominant = flip.detect_pose_flip()
    corrections = flip.predict_pose_fix_offset(states, dominant)
    corrections = flip.detect_shape_flip_in_pose(dominant, corrections)
    corrections = flip.detect_shape_flip(dominant, corrections)
    rotations, shape_turns = flip.fix_flip(corrections)
    chamfer = flip.measure_chamfer(dominant, shape_turns)
    jitter = flip.measure_jitter(frames, rotations)
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from scipy.stats import norm

from lib.mesh import chamfer
from lib.pose import camera_eye, canonical, to_matrix
from lib.voxel import GRID, keys, turn_cells, unpack

# blocks to create the placement of a frame
BLOCKS = 16
# polynomial order of the smoothed camera path, a quadratic follows a steady camera turn
SMOOTH_ORDER = 2


class Flip:
    """Pose and Shape flip detection, prediction and correction, over one sequence."""

    def __init__(self, rotations, strides, cameras=None, shapes=None):
        self.rotation = Rotation.from_matrix(to_matrix(canonical(rotations)))
        self.strides = list(strides)
        # object to world, M @ R.T per frame (if ground truth camera is available)
        self.world = None
        if cameras is not None:
            world = self.rotation.as_matrix() @ np.transpose(
                np.asarray(cameras, np.float64), (0, 2, 1)
            )
            self.world = Rotation.from_matrix(world)
        self.shapes = shapes
        self.length = len(self.rotation)
        self.allowance = None
        # filled shapes and filters, computed once
        self._filled, self._filters = {}, {}

    # ========================================= Helpers ========================================= #

    # Find the rotational step between two frames
    def _velocity(self, chain, stride):
        window_start = chain[-1 - stride]
        window_end = chain[-1]
        # step = (frame_end - frame_start) / (end - start)
        step = self.rotation[window_end] * self.rotation[window_start].inv()
        velocity = Rotation.from_rotvec(step.as_rotvec() / stride)
        return velocity

    # Apply velocity over the strides
    def _velocities(self, chain):
        return [self._velocity(chain, s) for s in sorted(self.strides) if len(chain) > s]

    # turn rotation angle to degrees
    @staticmethod
    def _degrees(rotation):
        return float(np.degrees(rotation.magnitude()))

    # largest noise that sequence can produce in MAD
    @staticmethod
    def _measure_noise(count):
        return np.sqrt(2 * np.log(count)) / norm.ppf(0.75)

    # Calculate difference between predicted and the actual rotation
    def _gap(self, frame_idx, velocity):
        # Predict expected rotation of the frame from the previous frame
        predicted = velocity * self.rotation[frame_idx - 1]
        # Compare prediction and the real rotation
        difference = self.rotation[frame_idx] * predicted.inv()
        return difference

    # Angular gap between what the Temporal Window predicts and the actual frame
    def _residuals(self):
        # Create table of residuals, one column per stride, one row per frame
        residual_table = np.full((self.length, len(self.strides)), np.nan)
        # Go over every frame
        for frame_idx in range(self.length):
            # Fill residual table
            for column, stride in enumerate(self.strides):
                # give space for the back window (frame_idx minus 1 minus stride)
                if frame_idx < stride + 1:
                    continue
                # Calculate the velocity between start and end of the window
                velocity = self._velocity(list(range(frame_idx - 1 - stride, frame_idx)), stride)
                # Fill the table with calculated velocity on the frame_idx row and stride column
                residual_table[frame_idx, column] = self._degrees(self._gap(frame_idx, velocity))
        return residual_table

    # Decide outlier threshold
    def _allowance(self, residuals):
        values = residuals[np.isfinite(residuals)]
        typical_residual = np.median(values)
        difference = np.abs(values - typical_residual)
        # k = sqrt(2 ln residual.length) / norm.ppf(0.75)
        # sqrt(2 ln residual.length) largest noise of residuals, in std
        # norm.ppf(0.75) converts std to median absolute deviation (MAD)
        k = self._measure_noise(len(values))
        # threshold = typical_residual + k * median(|residual minus typical_residual|)
        allowance = float(typical_residual + k * np.median(difference))
        return allowance

    # Create the chains of frames whose orientation is continuous, and jumps between them
    def _scan(self, allowance):
        chains, jumps, carried = [[0, 1]], [], None
        for frame_idx in range(2, self.length):
            chain = chains[-1]

            # Get velocities of the chain (stride)
            # If chain is too short use the last velocity
            velocities = self._velocities(chain) or [carried]
            carried = velocities[-1]
            # Calculate the gap between the predicted and the actual rotation, per velocity
            gaps = [self._gap(frame_idx, v) for v in velocities]
            # Calculate default gap which is gap between current and previous frame
            default_gap = self._gap(frame_idx, Rotation.identity())

            # Jump = if chain max gap > allowance and previous frame gap > allowance
            if (
                max(self._degrees(g) for g in gaps) > allowance
                and self._degrees(default_gap) > allowance
            ):
                # add gap between previous frame and current frame as jump
                jumps.append(default_gap)
                chains.append([frame_idx])
            else:
                chain.append(frame_idx)
        return chains, jumps

    # Convert filled voxel points into a canonical placement of blocks
    def _convert_blocks(self, points):
        # a turned cube reaches half its diagonal, so no block cuts it off
        reach = 0.5 * np.sqrt(3)
        edges = np.linspace(-reach, reach, BLOCKS + 1)
        counts, _ = np.histogramdd(points, bins=(edges, edges, edges))
        return counts.reshape(-1) / max(len(points), 1)

    # Fill the voxel shape of a frame
    def _fill_voxel(self, frame_idx):
        if frame_idx in self._filled:
            return self._filled[frame_idx]
        occupied = np.zeros((GRID, GRID, GRID), bool)
        cells = np.asarray(self.shapes(frame_idx), np.int64)
        occupied[cells[:, 0], cells[:, 1], cells[:, 2]] = True
        inside = np.ones_like(occupied)
        for axis in range(3):
            before = np.cumsum(occupied, axis=axis) > 0
            after = np.flip(np.cumsum(np.flip(occupied, axis), axis=axis), axis) > 0
            inside &= before & after
        self._filled[frame_idx] = np.argwhere(inside).astype(np.float64) / GRID - 0.5
        return self._filled[frame_idx]

    # Get canonical placement of a frame's shape
    def _placement(self, frame_idx, turn=None):
        points = self._fill_voxel(frame_idx)
        canonical_placement = self._convert_blocks(
            points if turn is None else points @ turn.as_matrix()
        )
        return canonical_placement

    # Get consensus placement of the dominant state frames
    def _dominant_placement(self, dominant):
        return np.mean([self._placement(i) for i in dominant["frames"]], axis=0)

    # cosine similarity between two placements
    @staticmethod
    def _cosine(placement, other):
        size = np.linalg.norm(placement) * np.linalg.norm(other)
        return float(placement @ other / size) if size else 0.0

    # lowest placement score after excluding the outliers
    def _lowest_placement_score(self, scores):
        scores = np.asarray(scores)
        typical = np.median(scores)
        # outlier_threshold = typical - k * MAD
        outlier_threshold = typical - self._measure_noise(len(scores)) * np.median(
            np.abs(scores - typical)
        )
        min_score = float(scores[scores >= outlier_threshold].min())
        return min_score

    # Score placement against dominant placement under one turn
    def _calculate_placement_score(self, target_placement, dominant, turn):
        key = (id(dominant), tuple(np.round(turn.as_quat(), 12)))
        if key not in self._filters:
            dominant_placement = self._dominant_placement(dominant)
            # Turn the dominant placement by the turn
            fixed_dominant_placement = np.mean(
                [self._placement(i, turn) for i in dominant["frames"]], axis=0
            )
            # Control how this turn affects the placement
            placement_filter = dominant_placement - fixed_dominant_placement

            # lowest score of a dominant frame, outliers excluded
            dominant_scores = [
                self._cosine(self._placement(i), placement_filter) for i in dominant["frames"]
            ]
            lowest_dominant_score = self._lowest_placement_score(dominant_scores)
            self._filters[key] = placement_filter, lowest_dominant_score

        placement_filter, lowest_dominant_score = self._filters[key]
        # positive: target placement same as dominant placement (shape stayed)
        # negative: target placement same as turned dominant placement (shape turned)
        # near zero: symmetric placement
        score = self._cosine(target_placement, placement_filter)
        return lowest_dominant_score, score

    # Get single turned frames in the pose flip states
    def _turned_frames(self, fix, dominant, lowest_dominant_score):
        if len(fix["frames"]) < 2:
            return []
        scores = np.array(
            [
                self._calculate_placement_score(self._placement(i), dominant, fix["offset"])[1]
                for i in fix["frames"]
            ]
        )
        typical = np.median(scores)
        spread = self._measure_noise(len(scores)) * np.median(np.abs(scores - typical))
        turned = (scores < -lowest_dominant_score) & (scores < typical - spread)
        return [frame_idx for frame_idx, is_turned in zip(fix["frames"], turned) if is_turned]

    # undecided chains inherit the decision of the nearest chain
    @staticmethod
    def _inherit_unknown(correction_list):
        for fix in correction_list:
            if fix["turn"] != "unknown":
                continue
            family = [
                f for f in correction_list if f["state"] == fix["state"] and f["turn"] != "unknown"
            ]
            if family:
                fix["turn"] = min(family, key=lambda f: abs(f["frames"][0] - fix["frames"][0]))[
                    "turn"
                ]
            else:
                fix["turn"] = "pose"

    # Every fix offset and its inverse, once per allowance
    def _get_fix_turns(self, correction_list):
        turns = []
        for fix in correction_list:
            for turn in (fix["offset"], fix["offset"].inv()):
                if all(self._degrees(turn * t.inv()) > self.allowance for t in turns):
                    turns.append(turn)
        return turns

    # ================================ Main task funtions called ================================ #

    # Detect the pose flip states and the dominant state of the sequence
    def detect_pose_flip(self, allowance=None):
        """Detect pose jumps in the sequence based on velocity of previous frames, against a given
        allowance or the sequence's own"""
        # Get the threshold for a jump
        self.allowance = self._allowance(self._residuals()) if allowance is None else allowance
        # Scan sequence to get the chains and jumps
        chains, jumps = self._scan(self.allowance)  # Get the chains and jumps

        # states: {"offset": offset, "chains": [chain], "frames": list(chain)}
        states, offset = [], Rotation.identity()
        # Calculate the offset of each chain, and group chains into states by offset via Daisy chain
        # Daisy chain: each chain's offset is the previous chain's offset plus the jump
        for index, chain in enumerate(chains):
            # bypass daisy chain if real camera exists, offset = mean world orientation of the chain
            if self.world is not None:
                offset = self.world[chain].mean()
            # First chain is zero
            elif index:
                offset = jumps[index - 1] * offset

            # Calculate change on the offset against every state, and take the nearest
            changes = [self._degrees(offset * state["offset"].inv()) for state in states]
            nearest = int(np.argmin(changes)) if states else None
            # If the change is within the allowance, add the chain to the nearest state
            matched = states[nearest] if states and changes[nearest] <= self.allowance else None
            if matched:
                matched["chains"].append(chain)
                matched["frames"].extend(chain)
                # if real camera exists, offset = mean world orientation of the frames in the state
                if self.world is not None:
                    matched["offset"] = self.world[matched["frames"]].mean()
                # back onto the state's own offset, so the jumps cannot accumulate their noise
                offset = matched["offset"]
            else:
                states.append({"offset": offset, "chains": [chain], "frames": list(chain)})

        # max number of frames in a state is the dominant state
        dominant = max(states, key=lambda s: len(s["frames"]))
        # with real cameras, a state within the dominant state's own spread is the dominant state
        if self.world is not None:
            states = self._merge_into_dominant(states, dominant)
        return states, dominant

    # Merge into the dominant state every state its own spread covers
    def _merge_into_dominant(self, states, dominant):
        spread = self.world[dominant["frames"]] * dominant["offset"].inv()
        bound = self._allowance(np.degrees(spread.magnitude()))
        kept = []
        for state in states:
            same = self._degrees(state["offset"] * dominant["offset"].inv()) <= bound
            if state is not dominant and same:
                dominant["chains"].extend(state["chains"])
                dominant["frames"].extend(state["frames"])
            else:
                kept.append(state)
        dominant["frames"].sort()
        dominant["offset"] = self.world[dominant["frames"]].mean()
        return kept

    # Predict the rotation fix of every state that is not dominant
    def predict_pose_fix_offset(self, states, dominant):
        """Predict the correction offset for non dominant states."""
        # correction_list: {"frames": list(frames), "offset": correction, "state": n, "turn": t}
        correction_list = []
        for number, state in enumerate(states):
            # Skip dominant state
            if state is dominant:
                continue
            # correction offset = dominant offset minus state offset
            correction = dominant["offset"] * state["offset"].inv()
            # one correction per chain
            for chain in state["chains"]:
                correction_list.append(
                    {"frames": list(chain), "offset": correction, "state": number, "turn": "pose"}
                )
        return sorted(correction_list, key=lambda fix: fix["frames"][0])

    # Detect shape flips in the pose flips and update correction_list
    def detect_shape_flip_in_pose(self, dominant, correction_list):
        """Update correction_list if there is also shape flip in the pose flips"""
        # skip if no shape is available
        if self.shapes is None:
            return correction_list

        turned_frames = []
        for fix in correction_list:
            # Score the chain placement under its own rotation fix
            chain_placement = np.mean([self._placement(i) for i in fix["frames"]], axis=0)
            lowest_dominant_score, score = self._calculate_placement_score(
                chain_placement, dominant, fix["offset"]
            )
            fix["score"], fix["lowest_dominant_score"] = score, lowest_dominant_score

            if lowest_dominant_score <= 0:
                fix["turn"] = "unknown"  # dominant frames do not agree
            elif score > lowest_dominant_score:
                fix["turn"] = "pose"  # only rotation fix
                # move single turned frames out of the pose chain
                for frame_idx in self._turned_frames(fix, dominant, lowest_dominant_score):
                    fix["frames"].remove(frame_idx)
                    turned_frames.append(dict(fix, frames=[frame_idx], turn="pose and shape"))
            elif score < -lowest_dominant_score:
                fix["turn"] = "pose and shape"  # rotation and shape fix
            else:
                fix["turn"] = "unknown"  # symmetric

        # unknown chains use the nearest decided chain of their own state
        self._inherit_unknown(correction_list)
        # single turned frames join after, so they never decide other chains
        correction_list = sorted(correction_list + turned_frames, key=lambda fix: fix["frames"][0])
        return correction_list

    # Detect shape only flips in the dominant state frames and update correction_list
    def detect_shape_flip(self, dominant, correction_list):
        """Update correction_list with the shape flips inside the dominant state."""
        # skip if no shape is available
        if self.shapes is None:
            return correction_list

        # Get the turns the sequence showed
        turns = self._get_fix_turns(correction_list)
        dominant_placement = self._dominant_placement(dominant)
        # lowest similarity of a dominant frame, outliers excluded
        lowest_dominant_similarity = self._lowest_placement_score(
            [self._cosine(self._placement(i), dominant_placement) for i in dominant["frames"]]
        )

        for frame_idx in sorted(dominant["frames"]):
            # Flag the frame if its placement reads as the dominant placement turned
            placement = self._placement(frame_idx)
            flagged = False
            for turn in turns:
                lowest_dominant_score, score = self._calculate_placement_score(
                    placement, dominant, turn
                )
                if lowest_dominant_score > 0 and score < -lowest_dominant_score:
                    flagged = True
            if not flagged:
                continue

            # Turn the frame back and score it against the dominant placement
            similarity = [
                self._cosine(self._placement(frame_idx, turn.inv()), dominant_placement)
                for turn in turns
            ]
            # Keep the best turn back only if it beats no turn and looks like a dominant frame
            best = int(np.argmax(similarity))
            beats_no_turn = similarity[best] > self._cosine(placement, dominant_placement)
            if beats_no_turn and similarity[best] >= lowest_dominant_similarity:
                correction_list.append(
                    {
                        "frames": [frame_idx],
                        "offset": Rotation.identity(),
                        "state": None,
                        "turn": "shape",
                        "shape_turn": turns[best].inv(),
                    }
                )

        return sorted(correction_list, key=lambda fix: fix["frames"][0])

    # Apply the predicted correction to the frames of every flipped chain
    def fix_flip(self, correction_list):
        """Apply every correction, return fixed rotations and shape turns."""
        # create copy of rotations and turns
        fixed = [self.rotation[i] for i in range(self.length)]
        turns = [Rotation.identity()] * self.length
        for fix in correction_list:
            for frame_idx in fix["frames"]:
                # apply the correction offset to the frame's rotation
                fixed[frame_idx] = fix["offset"] * self.rotation[frame_idx]
                # the shape moved with the pose, turn it back
                if fix["turn"] == "pose and shape":
                    turns[frame_idx] = fix["offset"].inv()
                # only the shape turned, turn it back
                elif fix["turn"] == "shape":
                    turns[frame_idx] = fix["shape_turn"]
        # Return the fixed rotations as quaternions in wxyz order, and the turn of every shape
        fixed_list = np.roll(Rotation.concatenate(fixed).as_quat(), 1, axis=1).tolist()
        return fixed_list, turns

    # =================================== Measurement helpers =================================== #

    # Calculate cells that exist in the shape at least half of the time
    def _majority_shape(self, dominant):
        packed = np.concatenate([keys(self.shapes(i)) for i in dominant["frames"]])
        cells, counts = np.unique(packed, return_counts=True)
        return cells[counts * 2 >= len(dominant["frames"])]

    # Chamfer of every frame against the majority shape, before and after the shape turns
    def measure_chamfer(self, dominant, turns):
        """Chamfer of every frame against the majority shape in grid cells, before and after."""
        majority = unpack(self._majority_shape(dominant))
        before, after = [], []
        for frame_idx, turn in enumerate(turns):
            cells = self.shapes(frame_idx)
            before.append(chamfer(cells, majority))
            # turn the cells where the fix turned the shape
            if self._degrees(turn) > 0:
                cells = turn_cells(cells, turn.as_matrix())
            after.append(chamfer(cells, majority))
        return {"chamfer_before": np.array(before), "chamfer_after": np.array(after)}

    # Camera distance from its smoothed path, before and after the fix
    def measure_jitter(self, frames, fixed_rotations):
        """Distance of the predicted camera from its smoothed path per frame, in object sizes."""
        # the scan's widest window, odd and no longer than the sequence
        window = min(2 * max(self.strides) + 1, (len(frames) - 1) // 2 * 2 + 1)

        # camera distance from its smoothed path
        def deviation(rotations):
            eyes = np.array([camera_eye(dict(f, rotation=r), 1) for f, r in zip(frames, rotations)])
            smooth = savgol_filter(eyes, window, SMOOTH_ORDER, axis=0)
            return np.linalg.norm(eyes - smooth, axis=1)

        return {
            "jitter_before": deviation([f["rotation"] for f in frames]),
            "jitter_after": deviation(fixed_rotations),
        }

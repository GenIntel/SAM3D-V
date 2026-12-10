
# Flip Detection and Preventing

## Context
SAM3D is a 3D reconstruction model that takes a frame and predicts the object's pose (rotation, translation and scale) together with its shape as a voxel grid, a mesh and gaussian splats. However, it has no understanding of what is front and what is back, so on objects that look alike from both sides it can predict the object turned half around. This problem is what we name as **Flip**. Frame by frame pose estimators are known to do this on symmetric objects [4, Sec. I, p. 56], [5].

This is a problem when we want to process a sequence of consecutive frames and create one consistent 3D reconstruction across them. The flip problem is observed in the backpack sequence (`506_72977_141839`) of the CO3D dataset. In this sequence, over frames 48 to 101, we observed a jump in the camera (the red prism) even though we don't see a drastic change in the pose x, y, z, while the rotation degree panel of the pose visual strays away from the orange CO3D line onto the grey flipped one. This proves there is a flip in SAM3D, as we guessed.

| frame | tx     | ty    | tz    | rotation_degree | turn_deg | d_rotation | CO3D <br>real camera |
| ----- | ------ | ----- | ----- | --------------- | -------- | ---------- | -------------------- |
| 59    | -0.073 | 0.102 | 1.248 | -64.93          | 295.1    | 4.0        | 2.7                  |
| 60    | -0.053 | 0.093 | 1.245 | -60.73          | 299.3    | 4.6        | 2.0                  |
| 61    | -0.047 | 0.094 | 1.210 | 126.83          | 126.8    | 172.5      | 2.3                  |
| 62    | -0.038 | 0.100 | 1.219 | -57.69          | 302.3    | 175.6      | 1.4                  |
| 63    | -0.038 | 0.106 | 1.239 | -56.37          | 303.6    | 1.6        | 1.3                  |

**tx**, **ty** and **tz** are the translation, which together with the rotation makes our pose.
**rotation_degree:** signed angle change from frame 0, within ±180
**turn_deg:** rotation degree since frame 0 mod 360 (what the pose panel shows)
**d_rotation:** amount of turn since the previous frame
**CO3D real camera:** amount the real camera turned since the previous frame

As it can be seen in d_rotation, from frame 60 to 61 there is a huge jump of 172.5 degrees even though the CO3D camera turns only 2.3 degrees and the pose (tx, ty, tz) is stable. The same behaviour can be seen from 61 to 62, 175.6 degrees back. turn_deg also supports this finding: from 60 to 61 and from 61 to 62 the turn degree changes by about 170 degrees, and rotation_degree supports it too, as its sign flips. This is a direct example of flipping.

## Definition
To detect flipping in a general sense we first need to define what flipping is in this context, which based on the above can be said as:

"**A flip is a frame or a chain of frames whose orientation breaks local temporal continuity and departs from the dominant state of the sequence.**"

This definition leaves two things to solve: 1. how to detect local temporal continuity, so we can detect an "orientation break", and 2. what the "dominant state" is.

To define these, I will use the terminology of **Optical Flow** [1], since it solves a similar problem. Optical flow tracks how pixels move between frames, and here we track how the predicted object rotation moves between frames. An "orientation break" is then what optical flow calls a motion discontinuity, and we find it through the "Flow Vector / Velocity" and "Local Smoothness" concepts.

| **Optical Flow**       | **Flip Detection**          | **What it means in practice**                                                                                                                             |
| ---------------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pixel                  | Predicted Object Rotation   | The fundamental data being tracked.                                                                                                                       |
| Flow Vector / Velocity | Rotational Step             | The amount of rotation from one frame to another.                                                                                                         |
| Local Smoothness       | Expected Trajectory         | The expectation of "regular" continuous rotation in the sequence, based on past and future frames.                                                        |
| Warping / Pyramid      | Temporal Window             | How far back the expected step is measured. A larger stride estimates it over more frames, so one noisy step does not set the prediction.                 |
| Flow Error             | Residual                    | The angular gap between what the Temporal Window predicts and the actual frame. The measure of the "jump"                                                 |
| Motion Discontinuity   | Orientation Jump / Teleport | The "cut" where rotation breaks from the "regular" expected trajectory. A sudden jump or teleportation of the camera.                                     |
| Outlier Threshold [3]  | Allowance                   | The dynamic threshold from the sequence's own residuals, median plus k times MAD, with k taken from the number of residuals, so the jumps it looks for cannot raise it. Controls the "Residual" cut |
| Motion Segment [2]     | Chain                       | A contiguous run of frames sharing the same orientation state. In perfect sequence there should be no "cut" in chain. Cut means flip or outlier happened. |
| Ego-motion             | Dominant State              | The consensus or dominant camera state throughout the entire sequence.                                                                                    |

Seen through optical flow, a flip is a motion discontinuity in the rotation. Find it, measure it and turn it back: that is the **Flip Detection and Preventing** task.

## Method

The initial method focused on the rotation. After implementing detection, prediction and correction
over the rotation we realised that even where rotation_deg is fixed and mostly aligned with CO3D, we
still see the shape flipped in the voxel renders. Debugging this showed it comes from SAM3D's
canonical placement. Stage 1 of SAM3D has two separate decoders, one for the pose and one for the
voxels, so even when we fix the rotation in the world, the shape can still look flipped if the voxel
decoder predicted a different canonical placement for it. Worse, if the rotation and the canonical
placement are both flipped, the raw 3D looks correct even though the rotation is wrong in the panel.

That is why the method also detects a canonical placement difference, on the same idea as the
dominant state. We take the canonical placement of the shape in SAM3D's grid over the dominant
state's frames, then check every chain we are about to fix against it. If a chain's placement is the
same as the dominant one, the shape did not move and only the rotation fix is applied. If it is the
dominant one turned by the fix, the shape moved with the pose, so we apply the canonical placement
fix along with the rotation fix. The check needs no camera.
If it is symmetric we cannot decide, so the chain inherits the decision of the nearest decided chain
of its own state. Inside a pose only chain, a single frame whose own placement reads turned, beyond
the band and outside the chain's own spread, takes the shape turn as well. A frame is never taken
out of a pose and shape chain this way. This behaviour is controlled by the `shape_flip_detection_in_pose` config key.

A shape can also turn while the pose holds. These frames sit in the dominant state, so no chain
flags them. `detect_shape_flip` checks every dominant frame under every turn the sequence showed, and
corrects only its shape when turning it back brings it closer to the dominant placement. This
behaviour is controlled by the `shape_flip_detection_out_pose` config key.

With real cameras, a state whose orientation differs from the dominant state's by no more than the
dominant state's own spread (its frames' world orientations around their mean, bounded as the
allowance bounds the residuals) is the dominant state seen with its usual noise, not a flip, and is
merged into it. On a steady sequence the allowance is a few degrees, and without this step two
nearly equal orientations would read as a flip.

```python
// Detect flipped states in the sequence and return the dominant state
detect_pose_flip(sequence):
    # Setup Temporal Window
    if config.temporal_window == true:
        strides = config.strides # e.g., [1, 2, 4, 8]
    elif config.temporal_window == false:
        strides = [1]
    else:
        error("Incorrect value for the temporal window")

    # Create angular gap table row:frame, column:stride, value:residual
    # residual = gap between the rotation the stride's velocity predicts and the actual rotation
    residuals = get_residuals(sequence, strides)
    # Calculate the dynamic allowance(threshold) based on residuals
    # k = sqrt(2 ln residual.length) / norm.ppf(0.75), the universal threshold [3]
    # sqrt(2 ln residual.length) largest noise of residuals, in std
    # norm.ppf(0.75) converts std -> median absolute deviation (MAD)
    # threshold = median(residuals) + k * median(|residual - typical_residual|)
    global_allowance = calculate_sequence_allowance(residuals)

    chains = [ new Chain(frame 0, frame 1) ]
    jumps = []

    # Scan the sequence to create chains
    # chain = run of frames whose orientation is continuous
    for frame_idx from 2 to sequence.length:
        chain = chains.last

        # Get velocities of the chain (stride)
        # If chain is too short use the last velocity
        velocities = velocities_of(chain, strides) or [carried_velocity]
        carried_velocity = velocities.last

        # Calculate the gap between the predicted and the actual rotation based on the velocity
        # gap = frame.rotation - (velocity * previous_frame.rotation)
        gaps = [ gap(sequence, frame_idx, velocity) for velocity in velocities ]
        # Calculate default gap which is gap between current and previous frame
        default_gap = gap(sequence, frame_idx, identity)

        # Jump = if chain max gap > allowance and previous frame gap > allowance
        if max(angle_of(gaps)) > global_allowance and angle_of(default_gap) > global_allowance:
            jumps.append(default_gap) # add gap between previous frame and current frame as jump
            chains.append(new Chain(frame_idx))
        else:
            chain.append(frame_idx)

    # Daisy chain the offsets, each chain's offset is the previous chain's offset plus the jump.
    # Only the jump across a cut is measured, so the camera's own turning never enters the offset.
    states = []
    offset = identity

    for index, chain in chains:
        # bypass daisy chain if real camera exists, offset = mean world orientation of the chain
        if config.ground_truth_camera:
            offset = mean(world of chain.frames)
        elif index > 0:
            offset = jumps[index - 1] * offset

        # the nearest state within the allowance
        matched_state = find_nearest_state(offset, states, global_allowance)
        if matched_state exists:
            matched_state.add(chain)
            # if real camera exists, offset = mean world orientation of the frames in the state
            if config.ground_truth_camera:
                matched_state.offset = mean(world of matched_state.frames)
            offset = matched_state.offset # snap back, so the jumps cannot accumulate their noise
        else:
            states.append(new State(chain, offset))

    # The state covering the most frames, so the fewest frames are corrected
    dominant_state = get_state_with_most_frames(states)
    # with real cameras, a state within the dominant state's own spread is the dominant state
    if config.ground_truth_camera:
        spread_bound = calculate_sequence_allowance(angle(world of dominant_state.frames, dominant_state.offset))
        merge_into(dominant_state, [s for s in states if angle(s.offset, dominant_state.offset) <= spread_bound])

    return states, dominant_state

// Predict offset correction on flipped chains
predict_pose_fix_offset(states, dominant_state):
    correction_list = []

    for state in states:
        if state == dominant_state:
            continue # No fix

        # The offset correction to be applied to reverse the flip
        offset_correction = dominant_state.offset - state.offset

        # one correction per chain, the shape can move on one chain of a state and not another
        for chain in state.chains:
            correction_list.append({
                "chain_frames": chain.frames,
                "offset": offset_correction
            })

    return correction_list

// Score a placement against the dominant placement under one turn
calculate_placement_score(target_placement, dominant_state, turn):
    # Get the canonical placement of the shape in SAM3D's grid
    placement(frame) = get_placement(fill(frame.cells))

    # Get the consensus on canonical placement on dominant state frames
    dominant_placement = mean(placement(frame) for frame in dominant_state.frames)

    # Turn the dominant placement by the turn
    fixed_dominant_placement = apply_rotation(dominant_placement, turn)
    # Control how this turn affects the placement
    filter = dominant_placement - fixed_dominant_placement

    # Note: SAM3D predicts the pose and the canonical placement in different decoders, so a flipped
    # chain can keep its shape in the grid, or turn it together with the pose.

    # Positive = target placement same as dominant placement -> shape stayed
    # Negative = target placement same as turned dominant placement -> shape turned
    # Near Zero = symmetric placement
    # cosine score = (a · b) / (|a| · |b|) a = target_placement, b = filter
    score = cosine_similarity(target_placement, filter)

    # band = lowest score of a kept dominant frame, outliers excluded
    dominant_scores = [cosine_similarity(placement(frame), filter) for frame in dominant_state.frames]
    typical = median(dominant_scores)
    # k as in the allowance
    outlier_threshold = typical - k * MAD(dominant_scores)
    lowest_dominant_score = min(s for s in dominant_scores if s >= outlier_threshold)

    return lowest_dominant_score, score

// Detect shape flips in the pose flips and update correction_list
detect_shape_flip_in_pose(sequence, dominant_state, correction_list):
    turned_frames = []

    # Go over the chains that need fixing and see if the shape moved along with the pose
    for fix in correction_list:
        # Score the chain placement under its own rotation fix
        chain_placement = mean(placement(frame) for frame in fix.chain_frames)
        lowest_dominant_score, score = calculate_placement_score(chain_placement, dominant_state, fix.offset)

        if lowest_dominant_score <= 0:
            fix.turn = unknown                  # dominant frames do not agree under this turn
        elif score > lowest_dominant_score:
            fix.turn = pose                     # only rotation fix
            # Score every frame of the pose chain on its own
            frame_scores = [calculate_placement_score(placement(frame), dominant_state, fix.offset) for frame in fix.chain_frames]
            for frame, frame_score in zip(fix.chain_frames, frame_scores):
                # turned alone: beyond the band and an outlier of its chain (median - k * MAD, k as in the allowance)
                if frame_score < -lowest_dominant_score and frame_score < median(frame_scores) - k * MAD(frame_scores):
                    fix.chain_frames.remove(frame)
                    turned_frames.append({"chain_frames": [frame], "offset": fix.offset, "turn": pose_and_shape})
        elif score < -lowest_dominant_score:
            fix.turn = pose_and_shape           # rotation and shape fix
        else:
            fix.turn = unknown                  # cannot tell, symmetric under this turn

    # unknown chains use the nearest decided chain of their own state
    inherit_unknown(correction_list)
    # single turned frames join after, so they never decide other chains
    return correction_list + turned_frames

// Detect shape only flips in the dominant state frames and update correction_list
detect_shape_flip(sequence, dominant_state, correction_list):
    # Get the turns the sequence showed, every fix offset and its inverse
    turns = get_fix_turns(correction_list)
    # Get the consensus on canonical placement on dominant state frames
    dominant_placement = mean(placement(frame) for frame in dominant_state.frames)
    # Lowest similarity of a dominant frame to the consensus, outliers excluded as in the band
    dominant_similarity = [cosine_similarity(placement(f), dominant_placement) for f in dominant_state.frames]
    lowest_dominant_similarity = min(s for s in dominant_similarity if not outlier(s))

    # Go over dominant state frames to check shape only flips
    for frame in dominant_state.frames:
        flagged = false
        similarity = []

        for turn in turns:
            # Flag the frame if its placement reads as the dominant placement turned
            lowest_dominant_score, score = calculate_placement_score(placement(frame), dominant_state, turn)
            if lowest_dominant_score > 0 and score < -lowest_dominant_score:
                flagged = true

            # Turn the frame back and score it against the dominant placement
            turned_back = placement(turn_cells(frame.cells, inverse(turn)))
            similarity.append(cosine_similarity(turned_back, dominant_placement))

        # Keep the best turn back only if it beats no turn and looks like a dominant frame
        # a rebuilt shape stays below every dominant frame under any turn, so it is left alone
        best = argmax(similarity)
        beats_no_turn = similarity[best] > cosine_similarity(placement(frame), dominant_placement)
        if flagged and beats_no_turn and similarity[best] >= lowest_dominant_similarity:
            frame.shape_turn = inverse(turns[best])

    # Add one shape only correction per flagged frame, pose untouched
    for frame with shape_turn:
        correction_list.append({
            "chain_frames": [frame],
            "offset": identity,
            "turn": shape,
            "shape_turn": frame.shape_turn
        })

    return correction_list

// Apply the predicted offset correction to the flipped chains
fix_flip(sequence, correction_list):
    # Iterate through the chunks that need fixing
    for fix in correction_list:
        for frame in fix.chain_frames:
            frame.rotation = apply_offset_fix(frame.rotation, fix.offset)
            if fix.turn == pose_and_shape:
                # the shape moved with the pose, turn it back
                frame.cells = turn_cells(frame.cells, inverse(fix.offset))
            elif fix.turn == shape:
                # only the shape turned, turn it back
                frame.cells = turn_cells(frame.cells, fix.shape_turn)

    return sequence

// Run the flip task on one sequence
flip_task(sequence):
    states, dominant_state = detect_pose_flip(sequence)
    correction_list = predict_pose_fix_offset(states, dominant_state)
    correction_list = detect_shape_flip_in_pose(sequence, dominant_state, correction_list)
    correction_list = detect_shape_flip(sequence, dominant_state, correction_list)
    return fix_flip(sequence, correction_list)


```

The scan and the state matching follow the same pattern as [4, Sec. III, pp. 58 to 59]: a constant velocity prediction, and a measurement that joins the closest track within a threshold or opens a new one. There the threshold is set by hand and camera poses are required. Here the allowance comes from the sequence, and the camera is optional, used the way [5] uses SLAM camera poses for symmetric objects.

## Code
The code replicates the pseudo code one function at a time.

- `src/lib/flip.py`: flip detection and correction maths.
    - `detect_pose_flip()`, `predict_pose_fix_offset()`, `detect_shape_flip_in_pose()`, `detect_shape_flip()` and `fix_flip()` are here, with their helpers `_velocity()`, `_gap()`, `_residuals()`, `_allowance()` and `_scan()`. `detect_pose_flip()` takes a given allowance in place of the sequence's own, which the measurement reporters use to judge every method of a video by SAM3D's.
- `src/lib/measurement.py`: `flip_kinds()` runs the detector on every measured row, which gives the canonical flips and pose jumps of the consistency tables.

The allowance comes from the sequence itself, its calculation is explained in the pseudo code. Here it is derived as 17.1 degrees.

Ground truth camera off:

```
sequence 506_72977_141839, 202 frames, strides [1, 2, 4, 8]
allowance 17.1 deg, 7 states
ground truth camera: NO

state  offset from dominant  frames  chains
    1                  17.9      43  0-39, 42-42, 61-61, 91-91
    2                 161.2       2  40-40, 44-44
    3                 167.7       1  41-41
    4                 160.6       1  43-43
    5                   0.0     103  45-45, 47-47, 52-52, 102-201  dominant
    6                 173.7       1  46-46
    7                 170.6      51  48-51, 53-60, 62-90, 92-101

===== Final Correction List with shape only flip fixes =====

13 corrections over 99 frames

correction  frames  offset   shape   score  lowest  turn             first frames
         1      40    17.9     0.0    0.08   -0.05  pose             0, 1, 2, 3, 4, 5
         2       1   161.2     0.0    0.31    0.11  pose             40
         3       1   167.7     0.0    0.40    0.19  pose             41
         4       1    17.9     0.0    0.08   -0.05  pose             42
         5       1   160.6     0.0    0.34    0.14  pose             43
         6       1   161.2     0.0    0.31    0.11  pose             44
         7       1   173.7     0.0    0.31    0.03  pose             46
         8       4   170.6   170.6   -0.09    0.01  pose and shape   48, 49, 50, 51
         9       8   170.6   170.6   -0.06    0.01  pose and shape   53, 54, 55, 56, 57, 58
        10       1    17.9     0.0    0.08   -0.05  pose             61
        11      29   170.6   170.6   -0.06    0.01  pose and shape   62, 63, 64, 65, 66, 67
        12       1    17.9     0.0    0.09   -0.05  pose             91
        13      10   170.6     0.0    0.04    0.01  pose             92, 93, 94, 95, 96, 97

===== Flip Stats =====

measure                      before   after
chamfer to majority, cells    1.117   1.195
camera jitter, object sizes   0.275   0.098
```

Ground truth camera on:

```
sequence 506_72977_141839, 202 frames, strides [1, 2, 4, 8]
allowance 17.1 deg, 6 states
ground truth camera: YES

state  offset from dominant  frames  chains
    1                   0.0     146  0-39, 42-42, 45-45, 47-47, 52-52, 61-61, 91-91, 102-201  dominant
    2                 168.9       2  40-40, 44-44
    3                 179.5       1  41-41
    4                 177.0       1  43-43
    5                 176.6       1  46-46
    6                 177.7      51  48-51, 53-60, 62-90, 92-101

===== Final Correction List with shape only flip fixes =====

9 corrections over 56 frames

correction  frames  offset   shape   score  lowest  turn             first frames
         1       1   168.9     0.0    0.31    0.13  pose             40
         2       1   179.5     0.0    0.40    0.21  pose             41
         3       1   177.0     0.0    0.34    0.16  pose             43
         4       1   168.9     0.0    0.32    0.13  pose             44
         5       1   176.6     0.0    0.28    0.02  pose             46
         6       4   177.7     0.0   -0.14   -0.01  pose             48, 49, 50, 51
         7       8   177.7     0.0   -0.12   -0.01  pose             53, 54, 55, 56, 57, 58
         8      29   177.7     0.0   -0.10   -0.01  pose             62, 63, 64, 65, 66, 67
         9      10   177.7     0.0    0.04   -0.01  pose             92, 93, 94, 95, 96, 97

===== Flip Stats =====

measure                      before   after
chamfer to majority, cells    1.092   1.092
camera jitter, object sizes   0.275   0.101
```



## Comparison Visualization

```
    SAM3D Flip Correction   <sequence>   <run>   <frame>   <frames>   <states>   <allowance>   <FLIP or NO FLIP>

--------|--------------------------|  top front   below back   corner  |--------------------------
        |                          |                                   |
        |  raw     [camera path]   |  [voxel]     [voxel]      [voxel] |  raw translation
        |  sam3d                   |                                   |  raw rotation deg
 photo  |  rotation                |                                   |  raw chamfer cells
        |--------------------------|-----------------------------------|--------------------------
        |  fixed   [camera path]   |  [voxel]     [voxel]      [voxel] |  fixed translation
        |  sam3d                   |                                   |  fixed rotation deg
        |  rotation                |                                   |  fixed chamfer cells
--------|--------------------------|-----------------------------------|--------------------------
```

Each voxel box is the frame's own cells in the canonical grid with the predicted camera drawn
beside them, so a flipped frame shows the camera off the orbit, and shows the shape turned as well
where SAM3D moved it with the pose.

## References
[1] T. Brox, A. Bruhn, N. Papenberg and J. Weickert, "High Accuracy Optical Flow Estimation Based on a Theory for Warping", ECCV 2004, LNCS 3024, pp. 25 to 36. [PDF](https://www.mia.uni-saarland.de/Publications/brox-eccv04-of.pdf)

[2] T. Brox and J. Malik, "Object Segmentation by Long Term Analysis of Point Trajectories", ECCV 2010, LNCS 6315, pp. 282 to 295. [PDF](https://lmb.informatik.uni-freiburg.de/people/brox/pub/brox_eccv10.pdf)

[3] D. L. Donoho and I. M. Johnstone, "Ideal Spatial Adaptation by Wavelet Shrinkage", Biometrika 81(3), 1994, pp. 425 to 455. [PDF](https://imjohnstone.su.domains/WEBLIST/1994/isaws.pdf)

[4] K. Zorina, V. Priban, M. Fourmy, J. Sivic and V. Petrik, "Temporally Consistent Object 6D Pose Estimation for Robot Control", IEEE Robotics and Automation Letters 10(1), 2025, pp. 56 to 63. [arXiv:2605.02708](https://arxiv.org/abs/2605.02708)

[5] N. Merrill, Y. Guo, X. Zuo, X. Huang, S. Leutenegger, X. Peng, L. Ren and G. Huang, "Symmetry and Uncertainty Aware Object SLAM for 6DoF Object Pose Estimation", CVPR 2022, pp. 14881 to 14890. [arXiv:2205.01823](https://arxiv.org/abs/2205.01823)





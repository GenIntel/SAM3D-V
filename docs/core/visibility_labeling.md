# Visibility Labeling Task

## Context
The main goal of this task is to create visibility labeling for the SAM3D generated shapes. Our aim is making shapes more consistent and accurate, and to make this possible we aim to aggregate the shape between frames based on its "known" parts. We hope this allows us to create a consistent shape in an online way, like completing a sculpture while seeing it. However, to make this possible we need to know which parts of the shape are visible in the existing frame, which SAM3D does not provide.

We aim to use this visibility labeling to train an adapter to extract information from full attention maps in a sparse way so we can retrieve the information we need to aggregate the shape between frames. This way we can learn where the information is without having to look at the full attention maps.

We looked for an external tool to help with this, but none gives what we need. Point trackers (CoTracker3, SpatialTrackerV2) give a visible or occluded flag per tracked point for 2D tracks, not for 3D cells. Multi view models (VGGT, Depth Anything 3) give consistent pointmaps and cameras but no visibility.

So we developed our own solution based on what we have.

## Method

The method depends on the accuracy of the pointmap. We knew we could not trust SAM3D's predictions for pose or shape across the frames from previous investigations and visualizations. However, we know that the pointmap created by MoGe is accurate and consistent, based on the pointmap viewer. So we decided to use it as a reference for visibility.

The method overview can be seen in this diagram: ![visibility labeling method](assets/visibility-labeling-method-image.png)

The method has 7 steps:
1. Get the MoGe pointmap of each frame and apply the eroded mask to it, the mask edge band is unknown
2. Build a noise model once per sequence: place the masked pointmaps into one world with the CO3D scale and camera, and measure how much the frames disagree
3. Fit the SAM3D shape onto the masked pointmap to get it in the pointmap's camera frame, without starting from SAM3D's pose:
   - match DINOv2 patch features of the masked photo against SAM3D's textured mesh rendered from views around it, and fit the similarity that carries the matched mesh points onto their pointmap points by RANSAC
   - run Iterative Closest Point (ICP) from that pose on the masked pointmap thinned to one point per half cell
   - keep the pose of the two with the higher soft VSD (step 6)

   Geometry alone cannot place the shape on a flat close-up view, a car door slides and turns along itself, while the image features tell which part of the object the camera sees.
4. Cast a ray with the first hit rule from the MoGe camera to the fitted shape to get the seen, not seen and unknown surfaces
5. Transfer seen, not seen and unknown labels in shape to token level by using SAM3D's own decoder token layout
6. Score each fit with a soft VSD, using the noise model as the tolerance, and flag frames below (sequence's median - k * MAD)
7. Save the labels per frame in visibility.npz, and the per frame scores and kept flags in a json record

## Code 
- `src/lib/visibility_labeling.py`: the maths. `Frame` holds a frame's masked pointmap, its core and band and its CO3D placement, `pool_distances()` and `NoiseModel` the noise model, `match_pose()` the feature matching (`photo_patches()`, `mesh_patches()`, `mutual_matches()`, `ransac_similarity()`), `thin()` and `fit()` the ICP, `raycast()` the first hit ray casting and, with a margin, the cells a ray carves, `label_cells()` and `label_tokens()` the labels, `token_counts()` and `token_classes()` the seen and not seen cells and the class of every token on a grid, `soft_vsd()` and `gate()` the score and the gate.
- `src/tasks/visibility_labeling.py`: the task, registered as `visibility_labeling`. It reads a recorded per frame run, builds the noise model, fits and labels every frame, gates the sequence and draws a figure per frame.
- `config/tasks/visibility_labeling.yaml`: `run` and `sequence` name the per frame run to read, which must have saved voxels, pointmaps and meshes. `ray_cast` is the pose the labels are cast from, `fitted` (the fit of step 3) or `sam3d_pose` (SAM3D's own pose, step 3 skipped). `reference` is the surface the labels are cast against, `moge` (the saved pointmap, scaled into the dataset by its depth) or `gt_depth` (the dataset's own depth, already exact and in its own units, with `reference_stride` keeping every n-th row and column), and `noise.kind` is `pooled` or, for a reference that is already exact, `fixed` with `noise.sigma_cells`. With `gt_depth` the pose SAM3D predicted is multiplied into the dataset's units first, since SAM3D predicts in pointmap units, so the fit change and the VSD stay comparable across references. `border_pixels` is the mask erosion, `noise` sets the noise model, `figures` switches the figures on. `fit` sets step 3: `model` the DINOv2 weights, `azimuth_step` and `elevations` the render views, `confidence` and `max_draws` when RANSAC stops, `seed` the RANSAC seed joined with the frame name, `thin_cells` the ICP point spacing, `iterations` and `tolerance` the ICP.
- The fitted labeling runs on the GPU: DINOv2 and the mesh renders take about 1.4 GB per labeling. DINOv2 loads from the torch hub cache (`facebookresearch_dinov2_main`).

```
sam3dv infer -c tasks/visibility_labeling
```

## Output

Written under `<dataset.root_dir>/eval/visibility_labeling/`, keyed by a run id.

    <task>.<subset>.<run_id>.json                  the record
    <task>.<subset>.<run_id>.config.yaml           the resolved config that produced it
    <run_id>/<sequence>/<frame>/visibility.npz     the labels of one frame

`visibility.npz` holds:

**cells**, **cell_labels:** SAM3D's shell cells on the 64^3 grid and their class
**tokens**, **token_labels:** the raster index of every 16^3 token that holds a cell, and its class
**rotation**, **translation**, **scale:** the pose the labels are cast from

Classes are `0` unknown, `1` seen, `2` not seen.

The record holds `ray_cast`, `gate`, the lowest VSD a frame keeps, `noise_half_distance_cells`, where `P(same surface)` falls below a half, and one row per frame with the fit change, `fit_kept` (`feature`, `feature_icp` or `sam3d_pose`), `fit_matches` and `fit_inliers` of the feature matching, `fit_iterations` of the ICP, `vsd_before` and `vsd`, the cell and token counts per class and `kept`. Frames that fail the gate keep their labels, only `kept` marks them.

One figure per frame under `outputs/visibility_labeling/<run_id>/<category>/<sequence>/`: the frame, the pointmap and the masked pointmap, the labels on the frame, the fit before and after, and the labeled cells from the viewers' views and from the camera.

# DTC Data Download

The Digital Twin Catalog (DTC) DSLR captures give real photographs of scanned objects whose full
mesh is known, the hidden side included. Each capture is one object on a turntable seen by three
cameras at three heights, 40 photographs each at 9 degree steps, under one of two lightings.

## Download links

Sign up on the DTC page, https://www.projectaria.com/datasets/dtc/, and download two link files:
the DSLR download links and the objects download links. Place them in `data/dtc/cdn/`. The links
expire after 14 days.

## Downloader env

The downloaders ship with `projectaria-tools`, kept in a small env of its own:

```bash
conda create -y -n dtc python=3.12.4 pip=24.2
conda activate dtc
pip install projectaria-tools==1.5.5 requests tqdm
```

## Download

Data type `0` of the DSLR file is `main_groundtruth`: the png photographs, camera and object
poses, the metadata and a small environment map. Data type `1` is the HDR exr set, not needed.

```bash
aria_dataset_downloader -c data/dtc/cdn/DTC_DSLR_download_urls.json -o data/dtc/sequences -d 0
```

Answer `y` to take every capture, or add `-l <capture> ...` for some of them. Then the scanned
mesh of every downloaded capture, named by its `metadata.json`:

```bash
dtc_object_downloader -c data/dtc/cdn/DTC_objects_all_download_urls.json -o data/dtc/models \
    -l <model> ... -k 3d-asset_glb license metadata -x no_such_prefix
```

`-k` keeps the mesh, licence and metadata and skips the preview renders. `-x` takes a prefix that
matches no file key, `projectaria-tools` 1.5.5 stops without one when `-k` is given. A capture
already on disk is not fetched again, so a stopped download resumes.

## Preprocessing

```bash
sam3dv preprocess -c datasets/dtc -m meta
sam3dv preprocess -c datasets/dtc -m rgb
sam3dv preprocess -c datasets/dtc -m mask
sam3dv preprocess -c datasets/dtc -m point_cloud
sam3dv preprocess -c datasets/dtc -m depth
sam3dv data validate -c datasets/dtc
```

`meta` writes one sequence per camera ring of every capture, `<capture>_ring<k>`, ring 0 the
lowest, its cameras converted into the CO3D camera record. Rings are found along the turntable
axis the cameras turn around, so an object lying on its side splits like a standing one. A camera
whose pose leaves its ring's orbit is dropped and named in `dropped_frames`. A capture whose mesh
or photographs are not all on disk is skipped until they are. The category is the scanned
object's own, as a folder name, or the first word of its name when the object has none.

`mask` is every pixel whose ray hits the scanned mesh placed by the capture's object pose, and
`depth` its camera z inside the mask, zero elsewhere, on the rings `preprocess.depth.rings` names.
Both run one sequence at a time, each ray cast on every core. `point_cloud` is sampled over the
whole mesh surface. Images are linked, not copied.

## Output Structure

```
data/dtc/
├── cdn/          the two link files
├── sequences/    <capture>/png/im_0001.png, camera_poses.json, object_pose.json, metadata.json
└── models/       <model>/3d-asset.glb, metadata.json

data/dtc_prep/
├── meta/sequences_processed/test/<category>/<capture>_ring<k>.yaml
├── rgb/test/<category>/<sequence>/im_0041.png
├── mask/test/gt/<category>/<sequence>/im_0041.png
├── depth/test/gt/<category>/<sequence>/im_0041.npy
└── point_cloud/test/<category>/<sequence>.ply
```

# CO3D Data Download

The co3d repo is only a downloader, it is cloned to repo root.

```bash
git clone --depth 1 https://github.com/facebookresearch/co3d.git co3d
```

Then download through the config, `config/datasets/co3d.yaml`:

```bash
sam3dv download -c datasets/co3d                            # download data based on config
sam3dv download -c datasets/co3d --set dataset.categories=[hydrant]  # override any key
sam3dv download -c datasets/co3d --list                     # list available categories
sam3dv download -c datasets/co3d --dry-run                  # print what would be fetched, without fetching
```

Preprocessing turns this into the root everything else reads,
see [sam3dv-install.md](./sam3dv-install.md).

## Two download modes

`download.mode` in the config picks how the data arrives.

`sequences`, the default, fetches only the sequences a run needs out of the full category archives.
It reads each archive over http range requests, so a 20 GB archive is never downloaded to take one
335 MB sequence from it. `download.per_category` sets how many each category contributes, and they
are chosen by the `viewpoint_quality_score` the annotations carry, best first, a tie broken by name
so both machines pick the same set. A sequence without a point cloud is never picked, which drops
every redacted sequence with it. `download.skip` names sequences the pick passes over, per category.

`download.workers` is how many connections an archive is read over, since the server caps a single
one. A file already on disk at the right size is not fetched again, so a stopped download resumes
where it left off.

**Quote every sequence name.** YAML reads `455_64283_126636` as an integer, and an unquoted name
silently matches nothing.

`categories` runs the upstream downloader, whose smallest unit is a whole category.
`single_sequence_subset: true` then selects the small benchmark pool, roughly one sequence per
category, and `false` selects the full 5.5 TB dataset.

A category's first archive holds the annotations, the set lists and the licence. Both modes write it
whole, since every later stage reads it.

## Output Structure

```
data/co3d/
├── category_to_subset_name_list.json
└── car/
    ├── frame_annotations.jgz          per frame, paths and cameras
    ├── sequence_annotations.jgz
    ├── set_lists/  eval_batches/
    └── 621_101777_202473/
        ├── images/       frame000001.jpg
        ├── masks/        frame000001.png
        ├── depths/       frame000001.jpg.geometric.png
        └── depth_masks/  frame000001.png
```
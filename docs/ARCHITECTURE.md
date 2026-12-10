# Data & Code Organisation — a general architecture

This document describes the architecture that `big-bang` implements, stated in
project-neutral terms. It is meant to be readable as a **specification you can
re-implement**, not as a tour of one repository. Concrete `big-bang` names appear
only in the appendix.

Throughout, placeholders are written `<like_this>`:

| placeholder   | meaning                                                           |
| ------------- | ----------------------------------------------------------------- |
| `<root>`      | dataset root directory (one per dataset, outside the code repo)   |
| `<subset>`    | data split: `train` / `val` / `test` / …                          |
| `<category>`  | semantic class or scene grouping                                   |
| `<name>`      | sample (frame / instance) identifier, unique within a category     |
| `<sequence>`  | video / multi-view capture id, unique within a category (§1.5)     |
| `<modality>`  | one kind of per-sample payload (`rgb`, `depth`, `mask`, `mesh`, …)  |
| `<variant>`   | one production of a modality (e.g. which model produced the mask)  |

---

## 0. The two axes

The whole design is two orthogonal axes joined by one convention.

```
          DATA AXIS  (on disk, per dataset)          COMPUTE AXIS  (in code)
          ───────────────────────────────            ─────────────────────────
          raw source                                 preprocessor  ─┐
              │  preprocess                                          │ registry
              ▼                                                      │
          meta/  (source of truth)  ◀──────────────  dataset  ◀──────┤
              │                                          │           │
              │  rpath                                   ▼           │
              ▼                                      task ── method ─┤
          <modality>/  (payloads)                        │    loss   │
              │                                          ▼           │
              ▼                                      reporter ───────┘
          index/  (derived cache)                    visualizer
```

* **Data axis:** one directory tree per dataset. A metadata file — per sample, or
  per sequence for video — is the source of truth; every heavy artifact lives in
  its own modality tree and is referenced by a root-relative path.
* **Compute axis:** small abstract contracts (preprocessor, dataset, task,
  method, loss, visualizer, reporter), each with its own name→class registry.
* **The joint:** every component declares which *modalities* it needs or
  produces. Nothing else crosses the boundary. A task says "I need
  `[rgb, mask]`"; the dataset loads exactly those; the preprocessor guarantees
  they exist.

Everything below is an elaboration of these two axes.

---

## 1. Data axis — on-disk organisation

### 1.1 Layout

```
<root>/
├── meta/
│   ├── frames/<subset>/<category>/<name>.yaml           # bootstrapped metadata
│   ├── frames_processed/<subset>/<category>/<name>.yaml # metadata + modality records
│   ├── sequences/<subset>/<category>/<sequence>.yaml    # video datasets (§1.5)
│   ├── sequences_processed/<subset>/<category>/<sequence>.yaml
│   └── index/<tree>.<subset>.<binary>                   # derived cache (regenerable)
├── pairs/<subset>/<category>.<ext>                      # relational annotations
│   └── _index.<binary>                                  # derived cache (regenerable)
├── <modality>/<subset>/[<variant>/]<category>/<name>.<ext>              # frame payload
├── <modality>/<subset>/[<variant>/]<category>/<sequence>/<name>.<ext>   # frame of a video
├── <modality>/<subset>/[<variant>/]<category>/<sequence>.<ext>          # sequence payload
├── ...
├── <modality>/taxonomy/…                                # optional label spaces
├── eval/<task>/…                                        # task outputs + reports
└── raw/ | <SourceDump>/                                 # untouched original download
```

A still-image dataset uses `meta/frames/`; a video dataset uses
`meta/sequences/`; a dataset with both uses both. Four rules make this work, and
they are the only ones that matter:

1. **`meta/` is the source of truth.** Human-readable, diffable, greppable — one
   file per sample, or per sequence for video (§1.5). Everything else on disk is
   either a payload it points at or a cache derived from it.
2. **Payload trees mirror the meta tree.** `<modality>/<subset>/…/<category>/<name>`
   is the same suffix as `meta/…/<subset>/<category>/<name>`, with one optional
   `<sequence>` level in both. That parallelism is what lets you join modalities
   without a database, list what exists with `ls`, and shard by category or subset
   without bookkeeping.
3. **Paths stored in metadata are relative to `<root>`.** Never absolute. The
   dataset is then relocatable, shareable, and mountable at a different path on a
   cluster than on a laptop.
4. **Derived artifacts declare their freshness contract.** A cache that cannot
   say what invalidates it will silently serve stale data forever (§1.7).

### 1.2 The per-sample metadata file

A metadata file has three conceptual blocks. Only the third is prescribed by the
architecture; the first two are project schema.

```yaml
# ── identity (who this sample is) ────────────────────────────────
name: <name>
category: <category>
subset: <subset>

# ── intrinsic annotation (what is true about it, independent of any model) ──
#    size, camera intrinsics/extrinsics, boxes, keypoints, class labels, …
#    Project-defined. Keep it flat, numeric, and free of file paths.
<annotation_key>: <value>
...

# ── modalities (what has been produced for it) ───────────────────
modalities:
  <flat_modality>:                     # single production, no variants
    rpath: <modality>/<subset>/<category>/<name>.<ext>
    processed: true
    <provenance_key>: <value>          # free-form: model, params, metrics
  <variant_modality>:                  # multiple competing productions
    <variant_a>:
      rpath: <modality>/<subset>/<variant_a>/<category>/<name>.<ext>
      processed: true
      <provenance_key>: <value>
    <variant_b>:
      rpath: ...
      processed: true
```

The `modalities:` block is the contract:

* **`rpath`** — root-relative path to the payload. Its presence is what makes
  the payload discoverable; nothing scans directories at read time.
* **`processed: true`** — the completion flag. It is written **last**, after the
  payload file is on disk, so a crashed run leaves an absent or `false` record
  rather than a dangling reference. This makes preprocessing idempotent and
  resumable: re-running skips every sample already flagged, unless forced.
* **Everything else in the record is provenance.** Which model, which
  checkpoint, which resolution, which hyper-parameters, and any quality metric
  computed at production time. Provenance lives next to the artifact it
  describes, so a payload is never orphaned from the settings that made it.

Read access to a variant-keyed modality needs a pinned variant. When several
productions exist and none is pinned, **raise** — "nothing was produced" and "you
did not say which production" are different failures, and collapsing both to
"unavailable" is what lets one part of a framework consider a sample done while
another considers it missing. Returning the first would be worse: results would
depend on dict ordering.

**Flat vs. variant-keyed.** A modality is one or the other, and which one must be
declared **once**, centrally, and consulted everywhere — this is the single most
common place for an implementation to drift (see the appendix for how `big-bang`
got this wrong). Use variant-keyed whenever you expect to compare productions:
ground-truth vs. predicted, model A vs. model B, or a family of feature
extractors. Variants are cheap; migrating a flat modality to variant-keyed later
is not.

**Two-stage meta directories, and the trap in them.** `frames/` holds the
metadata as bootstrapped from the raw source; `frames_processed/` holds the same
files after modality records have been added. A sample is copied from the first
to the second on its first
successful production. The benefit is that a botched preprocessing run is undone
by deleting one directory, and the expensive-to-reconstruct bootstrap survives.
Writers always write to `frames_processed/`.

Readers prefer `frames_processed/` and fall back to `frames/` — **per sample, and
never per directory.** This is the single easiest place in the whole design to
lose data silently. A dataset spends most of its life partially processed, and
`frames_processed/<category>/` springs into existence as soon as the *first*
sample of that category is promoted. A reader that picks the processed directory
when it exists then sees only the promoted handful and reports a small dataset —
no error, no warning, and the next preprocessing stage, using the same
enumeration, "completes" having skipped nearly everything.

The defence is structural, not vigilance: **one enumerator, used by every
reader** — datasets, preprocessors, and any resolver that maps
`(category, name)` to a file. Union the names from both trees, then choose the
file per unit. Apply sample caps *after* merging, or a cap silently depends on
how far preprocessing happened to get. And expose the merged counts (`total` vs
`processed`) as a command, because a dataset length alone cannot answer "is this
finished".

### 1.3 Modalities

A **modality** is one kind of per-sample payload with a uniform on-disk
representation and a single loader. Typical families:

| family        | examples                              | typical storage        |
| ------------- | ------------------------------------- | ---------------------- |
| dense 2D      | rgb, depth, normals, mask, part maps  | image files, `.npy`    |
| geometry      | meshes, point clouds, canonical maps  | `.ply`/`.obj`, `.npy`  |
| sparse        | keypoints, boxes                      | in-metadata or `.yaml` |
| learned       | feature maps / per-point descriptors  | tensor dumps           |
| language      | captions, part names, anchored text   | `.json`/`.yaml`        |
| relational    | pairs, tracks, correspondences        | per-category files     |

The rules that make a modality well-formed:

* **One file per sample per variant, by default.** It costs inodes and buys
  random access, partial regeneration, per-sample debugging, and rsync-able
  incremental transfer — all of which you want while a dataset is being built
  and iterated on, which is most of its life.

  This is a default, not a law. Millions of small files punish networked
  storage (NFS metadata ops, object stores with per-key latency, cluster quotas
  counted in inodes), and a sharded backend — WebDataset tars, LMDB, Parquet —
  can be worth it for a *frozen* dataset streamed at high throughput. Treat it
  as a second backend behind the same `rpath` indirection, added once you have
  measured the loader on the storage you actually train from, and keep the
  one-file form as the authoring format. What must not change is the metadata
  contract: the record still names where the payload is, whatever "where" means
  for that backend.
* **Payload files carry data, not identity.** All identity and provenance live in
  metadata. A payload file is anonymous and reproducible from its record.
* **Label spaces are per-dataset, not global.** If a modality has discrete ids
  (part labels, keypoint schemas), store the taxonomy under
  `<modality>/taxonomy/…` inside the dataset root and attach it per sample. Two
  datasets may both have a `person` category with completely different part ids;
  a global label space silently merges them.
* **Sparse annotations that are small stay in the metadata file.** Keypoints and
  boxes are cheaper to read inline than as thousands of tiny files. The
  cross-over is roughly "does it survive being pretty-printed in YAML".

### 1.4 Relational data (pairs, tracks, correspondences)

Some annotations are not about one sample but about a *tuple* of samples. They do
not fit the per-sample metadata file and get their own tree:

```
<root>/pairs/<subset>/<category>.<ext>   # a list of records, one file per category
```

Each record references its endpoints by `(category, name)` — never by index into
some ordering, and never by absolute path — so it stays valid when samples are
added, removed, or filtered. Per-category files keep the read cost proportional
to what you actually use and let generation be parallelised by category.

Relational data is produced by a preprocessor like any other modality, and is
consumed by a *pair dataset* that resolves each endpoint through the normal
per-sample metadata path (§2.3).

### 1.5 Sequences — the temporal axis

Video and multi-view datasets (CO3D, ScanNet, any capture with a camera path) add
a second **entity**: the *sequence*. A frame still exists, but it now belongs to
something, and that something has annotations and payloads of its own.

Three decisions define the extension.

**1. The sequence is the metadata unit.** One file per sequence, holding an
ordered `frames:` list, *not* one file per frame:

```yaml
name: <sequence>                 # identity
category: <category>
subset: <subset>

<annotation_key>: <value>        # sequence-level annotation (camera path, quality)

modalities:                      # SEQUENCE-level payloads
  <modality>: {rpath: <modality>/<subset>/<category>/<sequence>.<ext>, processed: true}

frames:                          # ordered; the frame's own three blocks
  - name: <frame>
    <annotation_key>: <value>    # per-frame camera, bbox, timestamp
    modalities:                  # FRAME-level payloads
      <modality>:
        rpath: <modality>/<subset>/<category>/<sequence>/<frame>.<ext>
        processed: true
```

This is a scaling decision, and it is worth being explicit about why the
symmetric-looking alternative loses. CO3D is ~19k sequences and ~1.5M frames;
one metadata file per frame is 1.5M small files, which is a filesystem problem
(inode pressure, `ls` latency, slow rsync, slow directory scans at startup)
before it is a parsing problem. Shipping a layout you already know breaks on the
motivating dataset is not symmetry, it is a bug with a nice diagram.

The cost is real and should be stated: the sequence file is the **write unit**, so
per-frame writes are no longer independent. See rule 3 below.

**2. A sequence adds one directory level, not a second scheme.** One payload-path
template covers every case:

```
<modality>/<subset>/[<variant>/]<category>/[<sequence>/]<name>.<ext>
```

* still image      — no `<sequence>` component
* frame of a video — `<sequence>` present, `<name>` is the frame
* whole sequence   — no `<sequence>` component, `<name>` *is* the sequence id

So a sequence's own payload sits exactly where a still of that name would, one
level up from its frames' payloads. Nothing in the read path special-cases video.

**3. Idempotence stays per frame; sharding moves to the sequence.** These pull in
opposite directions and both matter:

* Per-frame completion records are what let a killed job over a 200-frame capture
  resume mid-sequence instead of restarting it.
* But all of a sequence's records live in one file, so two workers processing
  different frames of the same sequence would clobber each other. **Shard by
  sequence.** The metadata file is then written once per sequence — payloads are
  already on disk, so a crash before that write costs recomputation, never
  consistency.

**Why not model a sequence as a relational record.** A sequence looks like the
N-ary generalisation of a pair (§1.4), and reusing that tree is tempting. It
fails on the first real requirement: relational records reference samples but
carry no `modalities:` block, so there is nowhere to put a sequence-level payload
— and a point cloud per capture, a camera trajectory, a clip caption are exactly
what a video dataset has on day one. Pairs relate entities; sequences *are* one.

**Which modalities are which.** Frame-level vs. sequence-level is a property of
the modality, so it is declared once alongside `variant_keyed` and consulted
everywhere — never inferred at read time, never listed per dataset. A dataset
asked for `[rgb, point_cloud]` then serves each at its natural granularity
without the caller saying which is which.

**Frames are addressed by name, indexed by position.** Within one file a frame is
reached by list index; from *outside* (a pair annotation, a task record, a log) it
is reached by `(category, sequence, name)`. Name is the stable address: dropping
a corrupt frame from a sequence must not silently renumber every reference to it.

**Relational data over video.** A pair endpoint gains an optional `sequence`
field, and that single addition is what makes the two useful cases expressible:
*intra-sequence* pairs (two views of one capture, relative pose known from the
cameras) and *cross-sequence* pairs (two instances of a category). Everything
else about §1.4 is unchanged.

### 1.6 Task outputs

Task results go under `<root>/eval/<task>/` as machine-readable records, never as
printed tables only. Reports — figures and CSV — are derived from those files by
a separate reporting step (§2.7). The separation matters: it lets you re-plot,
re-aggregate, and compare runs months later without recomputing anything.

Three properties make a record usable a year later, and all three are cheap:

* **Run-scoped names, never overwritten.** A file the next run replaces cannot be
  compared against. Use a sortable timestamp plus a short random tail — a bare
  second-resolution stamp collides when two shards of an array job start
  together, and a collision here destroys a result silently.
* **The resolved config beside it.** Not the file in version control: `--set`
  overrides mean that file is not what ran (§3.3). Add the seed, the checkpoint
  identity, and the commit if you have them.
* **Per-sample values, or sufficient statistics — not just the aggregate.** A
  reporter that can only re-print a stored mean cannot change the metric, pool
  runs, or slice by category without re-running the model, which defeats the
  point of separating reporting from evaluation.

A project that outgrows flat files should graduate to immutable run directories
(`runs/<experiment>/<run-id>/` holding the config, environment, checkpoints,
`metrics.jsonl`, predictions and reports). The properties above are what matter;
the directory shape is a convenience.

### 1.7 Derived caches and their freshness contract

Parsing tens of thousands of small YAML files at every job start costs minutes.
The fix is a consolidated binary index (msgpack, arrow, npz — anything that
round-trips plain dicts) that collapses startup to one read:

```
<root>/meta/index/<frames_dir>.<subset>.<binary>
<root>/pairs/<subset>/_index.<binary>
```

An index is **always** a pure cache: the YAML remains authoritative, and a
missing, corrupt, or stale index must fall back to the slow path, never fail.
Every index therefore ships a documented freshness contract, and the contract has
to state *what it cannot detect*:

* **Per-file stamping** (`mtime`, `size` per source file) detects in-place edits.
  Appropriate when there are few source files, e.g. per-category pair lists.
* **Per-directory stamping** (dir `mtime` + entry count) is cheap for tens of
  thousands of files, but **does not detect in-place edits** — a directory's
  mtime changes when entries are added or removed, not when a file inside is
  rewritten. Since preprocessing edits metadata files in place, every producing
  stage must **rebuild the index after it runs**, and manual edits require a
  manual rebuild.
* Stamp a **version number** in the payload, and treat a mismatch as a miss.

Write indexes atomically (write to `.tmp`, then `rename`) so a concurrent reader
never sees a half-written file.

### 1.8 Preprocessing

Preprocessing is a set of **stages**, one per modality, forming a DAG:

```
meta ──▶ rgb ──▶ mask ──▶ mesh ──▶ nocs
          │        │
          ├──▶ depth ──▶ normals
          └──▶ features
```

Each stage declares its prerequisites (`requires = [<modality>, …]`), and the
runner orders co-requested stages accordingly. Two things it must *not* do:
silently pull un-requested prerequisite stages into the run (patching one
modality is the most common invocation, and re-running everything upstream is
expensive and surprising), or abort when a prerequisite is missing — real
datasets are partially processed all the time, so prerequisites are checked
**per sample** and unready samples are skipped with a count, not a crash.

Stages share one execution contract:

* **Idempotent.** Re-running skips samples already flagged `processed`, unless
  `force` is set. This makes crash-resume free.
* **Per-sample atomic.** Write the payload, *then* the metadata record. A stage
  killed halfway leaves a consistent dataset with fewer processed samples.
* **Shardable.** Every stage accepts `(categories, start_idx, end_idx)` so a
  cluster array job can split the work with no coordination. Since each sample
  writes its own metadata file, parallel shards never contend — for video, the
  unit that owns a file is the *sequence*, so shard by sequence (§1.5).
* **Configured, not hard-coded.** Stage parameters come from
  `preprocess.<modality>` in the dataset config, so a run is reproducible from
  the config alone, and the parameters are echoed into the modality record.
* **Force is per-stage.** Reprocessing masks must not invalidate meshes.

The runner exposes the same knobs for one modality or all of them, so
bootstrapping a dataset and patching one modality are the same command. Two
things it must **not** do: silently pull un-requested prerequisite stages into a
run (patching one modality is the most common invocation, and re-running
everything upstream of it is expensive and surprising), or abort when a
prerequisite is missing — real datasets are partially processed all the time, so
prerequisites are checked **per sample** and unready samples are skipped with a
count, not a crash.

**One modality, two producers.** The same segmenter applied to a folder of stills
and to the frames of a video is identical *work* under a different *iteration*,
and both must write the same modality. Separate the two names: a stage has a
registry name, and declares which modality it produces (defaulting to the same);
the dataset config picks the producer (`preprocess.<modality>.stage`). Without
this split, one of the two producers ends up owning the modality's name and the
other gets an awkward alias — which then leaks into every record it writes.

---

## 2. Compute axis — code organisation

```
<repo>/
├── config/
│   ├── datasets/<dataset>.yaml      # where the data is + how to preprocess it
│   ├── methods/<method>.yaml        # method hyper-parameters
│   ├── training/<experiment>.yaml   # data mix + losses + optimisation
│   └── inference/<experiment>.yaml  # which tasks, which methods, which report
├── src/
│   ├── core/                        # the abstract contracts + registry  ← stable
│   ├── lib/                         # pure helpers, no framework knowledge
│   ├── preprocess/                  # modality producers   (BasePreprocessor)
│   ├── dataset/                     # sample servers       (BaseDataset)
│   ├── methods/                     # models               (BaseMethod + capabilities)
│   ├── tasks/                       # evaluations          (BaseTask)
│   ├── losses/                      # supervision          (BaseLoss)
│   ├── visualizers/                 # qualitative output   (BaseVisualizer)
│   ├── reporters/                   # quantitative output  (BaseResults)
│   ├── cli.py                       # the single entry point
│   └── train.py / inference.py      # the two pipelines
├── scripts/                         # thin cluster/shell wrappers over the CLI
└── docs/
```

`core/` is the part that should almost never change. Everything else is a
directory of interchangeable plugins.

### 2.1 The registry

One generic name→class registry, instantiated once per component kind:

```python
TASKS = Registry("task")

@TASKS.register("<name>", *aliases)
class MyTask(BaseTask):
    ...
```

Registration sets the canonical `name` on the class and rejects a duplicate name
bound to a different class. The registry offers `get`, `names`, `list`,
`build(**kwargs)` and `from_config(cfg, **common)`.

Why this is worth the indirection: **adding a component touches exactly one
file.** No central `if/elif`, no dispatch dict to update, no import to add to a
factory. A string in a YAML file resolves to a class, and `list-<kind>` commands
enumerate what exists — so the registries are self-documenting and the CLI's help
is always accurate.

The cost is that a class only exists once its module has been imported. A single
`discovery` step imports the plugin packages for their registration side effects
before the CLI dispatches. Make it **tolerant**: a project that has no
`visualizers/` yet should not crash every command.

### 2.2 `from_config` — one construction protocol

Every registered class exposes:

```python
@classmethod
def from_config(cls, cfg, **common) -> "Self":
```

with a uniform strategy: read the component's own config block, merge in the
caller-supplied common parameters, and **forward only the keys this class's
`__init__` actually accepts** (introspect the signature). One call site
constructs every component regardless of which extras each one takes, and adding
a constructor argument requires no change to any caller.

Precedence is fixed and worth stating in the code: config block first, then
authoritative run parameters, then explicit overrides.

**Unknown keys in a component's own block must be an error.** Filtering to the
accepted parameters is what makes the uniform call site possible, but silently
dropping the rest turns `contant: 9` into a run that completes, uses the default,
and reports a number nobody can distinguish from a modelling result. Split the
two cases: a component's *own* block (`methods.<name>`, `preprocess.<modality>`)
is strict; *shared* blocks that several components read (a whole `dataset`
section) stay lenient, because there a key aimed at someone else is normal.

Two details this needs to get right. A `**kwargs` catch-all does not mean
"accepts anything" — follow it up the MRO to the first `__init__` that does not
forward, and validate against that union. And keys that *select* a component
rather than configure it (which stage produces this modality) are not parameters;
exclude them explicitly.

### 2.3 Datasets

Four shapes cover most needs:

* **Sample dataset** — one metadata file per item. Yields
  `{<modality>: value, …}` plus identity keys.
* **Pair (tuple) dataset** — one relational record per item. Yields the same
  modalities prefixed per endpoint (`src_<modality>`, `trg_<modality>`), plus the
  relational annotation itself.
* **Sequence dataset** — one video (or clip) per item. Yields sequence-level
  modalities once and frame-level modalities as an ordered list over the clip.
* **Video-frame dataset** — *the adapter*: one frame per item, flattened across
  sequences, in the **sample** shape.

That last one is what keeps video from becoming a parallel universe, and it is
worth stating as a design rule rather than an implementation detail: **a new
storage layout must be presentable in an existing item shape.** Because a
sequence-stored dataset can be served frame-by-frame, every task, method and loss
written for still images runs on it unchanged. Its samples carry `sequence`
alongside `category`/`name`, so a task that *wants* to group by sequence can, and
one that does not simply ignores the key.

**Temporal sampling is configuration, not task code** — `clip_length`,
`clip_stride`, `frame_sampling` (`all` / sliding `window` / `uniform` / `random`)
turn one sequence into one item, a sliding window of items, or a fixed-size
subsample. It belongs to the dataset because it changes what an *item is*, and
tasks are written against items. Make random sampling seed-deterministic, or two
runs of the same config are not comparable.

All shapes share one **modality loader table** — a `{<modality>: callable}` map
from modality to a load function — so they can never disagree about how a mask is
decoded. Seed it with generic loaders (image, array, tensor, yaml, json, mesh
path) and let a project register more. They likewise share one metadata resolver,
so `(category, name[, sequence])` means the same thing to a pair endpoint, a
flattened video frame, and a still.

Datasets take `modalities: list[str]` and load **only** those. This is the single
biggest performance lever in the whole design: the same dataset class serves a
task that needs `[rgb]` and a task that needs `[rgb, mask, mesh, features]`
without either paying for the other. The active task supplies the list (§2.4).

Path resolution goes: metadata → `modalities.<modality>` → (variant selection) →
`rpath` → `<root>/rpath` → loader. Variant selection reads a per-dataset choice
(`mask_type: <variant>`, `feature_type: <variant>`, …) from the config, so
switching from ground-truth to predicted masks is a one-line config change and no
code change anywhere.

Transforms stay **outside** the dataset (composable callables applied to the
sample dict) so the same dataset feeds evaluation, training, and visualisation
with different preprocessing.

### 2.4 Tasks

A **task** is an operation to be evaluated: correspondence, pose estimation,
segmentation, reconstruction. It declares:

```python
@TASKS.register("<task>")
class MyTask(BaseTask):
    required_modalities = ["<modality>", ...]      # what the dataset must load
    dataset_kind = "<sample|pair|sequence>"        # which dataset *shape* to build

    def run(self, cfg, **kwargs): ...
```

The declaration is the wiring: `build_dataset` passes `required_modalities`
straight into the dataset, so the loaded data is derived from the active task
rather than configured twice and drifting apart.

`dataset_kind` names an **abstract shape**, and the dataset config may remap it
(`dataset.kinds.<shape>: <concrete dataset>`). Which concrete class serves a shape
is a property of how that dataset is *stored*, not of the task, so a video dataset
maps `sample` to the video-frame adapter while a still dataset leaves it alone —
and no task ever names a storage layout. This one indirection is what lets an
existing evaluation run on a new kind of dataset with a two-line config edit.

Resolve the methods **before** building the dataset, and load the union of the
task's `required_modalities` and the methods'. A task states what its *metric*
needs; a method states what its *input* needs; the dataset must serve both. Build
first and a method's extra modality arrives as `None`, which looks like missing
data rather than a wiring mistake.

A task's `run` evaluates one or more **methods** against its dataset and writes
machine-readable records under `<root>/eval/<task>/`. It owns the *semantics* —
the coordinate frame, the units, the error metric, the notion of a valid
prediction — and that ownership must be documented at the task, because several
methods will implement it and none of them can be the authority.

### 2.5 Methods and capabilities

A **method** is anything that produces predictions: a pretrained model, a
trainable head, a classical algorithm, an external tool.

```python
@METHODS.register("<method>")
class MyMethod(BaseMethod, <Capability>, <OtherCapability>):
    supported_tasks = ("<task>", "<other_task>")
```

A **capability** is the typed interface one task expects from any method solving
it — a tiny ABC with one prediction call and a precisely documented contract
(input frame, output frame, units, shape, and what `None` means):

```python
class <Task>Capability(ABC):
    @abstractmethod
    def predict_<thing>(self, sample) -> Optional[<Type>]: ...
```

This is the crux of the plugin design, and it earns three properties:

* **Many-to-many.** One method can solve several tasks; one task can be solved by
  many methods; neither package imports the other. Capabilities live with the
  methods, so `methods/` never depends on `tasks/`.
* **Checked wiring.** `supports(<task>)` is validated when the CLI resolves
  `-m <method>` for a task, so a mismatch fails at startup with a clear message
  instead of an `AttributeError` mid-run.
* **Free defaults.** A capability may supply a default implementation on top of a
  simpler primitive — e.g. "implement dense features and inherit the standard
  matcher". New methods then implement one small function and get the full task
  for free, and every method that does so is compared under an identical
  downstream procedure.

`None` must mean "no prediction for this input", distinctly from a failure. Tasks
count it and report coverage; a method that silently returns a garbage default
is unfalsifiable.

### 2.6 Losses

A **loss** supervises one capability output against ground truth drawn from the
sample. It declares:

* `capability` — which key of the method's output it scores (overridable per
  config entry, so one loss can supervise different heads);
* `target_modalities` — the dataset modalities its ground truth needs, unioned
  into what the training dataset loads;
* whether it scores a single sample or a tuple (pair losses draw from a pair
  dataset);
* `weight`, plus an optional epoch schedule (`start_epoch`, `end_epoch`,
  `warmup_epochs`) so staged and ramped training are configuration, not code.

The training pipeline reads a **list** of loss entries from the config, builds
each through the registry, and sums their scheduled weights. Consequences worth
naming: adding a supervision signal is a YAML edit; the data requirements of a
training run are computed from its losses rather than maintained by hand; and an
ablation over loss weights or schedules touches no source file.

### 2.7 Reporters

A **reporter** is registered under the **task name** it reports on, and turns
task output records into figures and tables:

```python
@RESULTS.register("<task>")
class MyResults(BaseResults):
    def load(self, paths) -> Any: ...            # parse records → working structure
    def plot(self, data, out_dir, **opts) -> list[Path]: ...
    def table(self, data, out_dir, **opts) -> list[Path]: ...
```

Reporting is a separate command from running: metrics are recomputed from stored
records, never from a live model. This is what makes cross-run comparison,
re-aggregation, and paper-figure iteration cheap. Reporters run headless (force a
non-interactive plotting backend at import) because they run on cluster nodes.

### 2.8 Visualizers

A **visualizer** renders one modality of one sample as a single image panel; the
visualise command composes the requested panels side by side. A shared per-sample
context object caches the expensive shared work (image decode, mesh load, one
render) so `N` panels do not repeat it `N` times. Registered per modality, so
`--modalities rgb,mask,depth` needs no dispatch code.

### 2.9 `lib/` vs `core/`

`core/` holds the contracts and the registry — the things a plugin imports.
`lib/` holds pure functions with no framework knowledge: geometry, matching,
metrics, IO helpers, config loading. The rule is one-directional: `lib/` must
never import from `core/` or from a plugin package. Anything that both a task and
a reporter need (an accuracy curve, an AUC, a coordinate conversion) belongs in
`lib/`, not on a base class — base classes define contracts, not utilities.

Keep `core/` free of the CLI framework as well. Validation errors raised in
`core/` should be the project's own exception type, translated to CLI errors at
the CLI boundary; otherwise every library consumer inherits a dependency on your
argument parser.

---

## 3. Configuration

### 3.1 Four kinds of config

| directory   | answers                                                       | owns |
| ----------- | ------------------------------------------------------------- | ---- |
| `datasets/` | where is the data, how is it laid out, how is it preprocessed | `dataset.*`, `preprocess.*` |
| `methods/`  | model architecture and inference-time parameters              | `methods.<method>.*` |
| `training/` | which data mix, which losses, which optimisation              | `training.*` |
| `inference/`| which tasks, which methods, which report                      | `inference.*` |

An experiment config composes the others rather than restating them:

```yaml
defaults:
  - datasets/<dataset>
  - methods/<method>
  - _self_          # where this file's own keys are merged in

training:
  ...
```

The merge is layered and ordered; `_self_` marks the position of the current
file's own content in that order (so it can override a default, or be overridden
by one). Command-line overrides in dotted notation
(`--set training.epochs=20`) apply last, so any single value can be changed
without editing a file — which is what makes sweeps and smoke tests possible.

### 3.2 What belongs in config

* **In config:** paths, splits, category lists, modality variants, model
  hyper-parameters, loss lists and weights, data mixes, optimisation, output
  locations.
* **Not in config:** anything derivable. In particular, **the modality list is
  derived from the active task and losses** — never listed by hand — because a
  hand-maintained copy silently diverges and produces "missing modality" errors
  that look like data corruption.
* **Not in config:** semantics. Coordinate conventions and metric definitions
  live in code, at the task, documented once.

For multi-dataset training, express the mix as a list of entries naming a dataset
config, the roles it plays (`singles` / `pairs`), and the subsets to draw from.
Each entry keeps its own root, its own variants, and its own label taxonomies —
which is precisely how you avoid merging two incompatible label spaces because
two datasets happen to share a category name.

### 3.3 Provenance

Save the fully-resolved config next to every checkpoint and every result file. A
result whose exact configuration cannot be recovered is not reproducible, and
"the config file in git at that commit" is not sufficient once `--set` overrides
exist.

---

## 4. The CLI

One entry point, one subcommand per verb, and a `list-<kind>` command per
registry:

```
<cli> preprocess -c <dataset> -m <modality> [--force] [--categories …] [--start/--end]
<cli> train      -c training/<experiment>  [--set <dotted>=<value> …]
<cli> infer      -c inference/<experiment> [--set …]
<cli> visualize  -c <dataset> --modalities <a>,<b> [--max-samples N]
<cli> results    <task> [--out-dir …]
<cli> list-datasets | list-tasks | list-methods | list-losses | list-results | list-modalities
```

Properties that are worth designing for deliberately:

* **Every verb is config-driven**, with flags only for run-shape (sharding,
  force, verbosity) and `--set` for everything else. A command is then fully
  described by "config name + overrides", which is exactly what you paste into a
  paper appendix or a job script.
* **`list-*` commands read the registries**, so they cannot go out of date, and
  they print each class's docstring first line — which makes a one-line class
  docstring a load-bearing piece of documentation.
* **Shell scripts under `scripts/` stay thin.** They allocate cluster resources
  and call the CLI. No logic lives in bash.

---

## 5. Extension checklist

The value of the architecture is that each of these is a single-file change.

| To add …            | Do                                                                                   |
| ------------------- | ------------------------------------------------------------------------------------ |
| a **modality**      | declare it (level, variant policy, loader, `requires`), subclass the preprocessor, register it, add its config block (and a visualizer if it should be viewable) |
| a **dataset**       | write `config/datasets/<name>.yaml`; run the bootstrap stage; run the modality stages |
| a **video dataset** | as above, plus: bootstrap into `meta/sequences/`, declare any sequence-level modalities, and map `dataset.kinds.sample` to the video-frame adapter so existing tasks work unchanged |
| a **task**          | subclass the task, declare `required_modalities` + `dataset_kind`, define its capability ABC, document the semantics |
| a **method**        | subclass the method, mix in the capabilities of the tasks it solves, list them in `supported_tasks`, add `config/methods/<name>.yaml` |
| a **loss**          | subclass the loss, declare `capability` + `target_modalities`, register it, add an entry to a training config |
| a **report**        | subclass the reporter, register it under the task name, implement `load`/`plot`/`table` |
| an **experiment**   | a YAML file in `training/` or `inference/` composing existing pieces — no code       |

Before a long run, construct everything the config names without executing it
(unknown keys, unregistered names, a method listed under a task it cannot solve),
and print what is on disk with merged `total`/`processed` counts per category.
Both are cheap commands and both catch a class of mistake that otherwise surfaces
an hour into a job, or never at all.

---

## 6. Design rules, condensed

1. Metadata is the source of truth; payloads are referenced, never scanned.
2. Paths in metadata are relative to the dataset root.
3. Payload trees mirror the metadata tree.
4. Write the payload, then the completion flag. Never the reverse.
5. Provenance lives in the record next to the artifact it describes.
6. Declare once, centrally, which modalities are variant-keyed and at which
   level (frame or sequence) they live.
7. Preprocessing stages are idempotent, shardable, and declare their inputs.
   Shard by whatever unit owns a metadata file.
8. Caches are pure and state what invalidates them; the slow path always exists.
9. Components declare what they need; the framework wires it. No hand-maintained
   modality lists.
10. Tasks own semantics; methods own predictions; capabilities are the contract
    between them. A task names an item *shape*, never a storage layout — so a new
    layout is adopted by presenting it in an existing shape, not by rewriting the
    tasks.
11. Results are written as records — run-scoped, never overwritten, with the
    resolved config beside them; reports are derived from records.
12. `core/` knows nothing about the CLI; `lib/` knows nothing about `core/`.
13. Every component is a registry entry, constructed by `from_config`. Unknown
    keys in a component's own block are an error.
14. Adding a component touches one file — which means discovering plugin modules
    individually, not re-exporting them from a package `__init__`.
15. One enumerator reads the metadata trees, merging them per sample. Anything
    that answers "what does this dataset contain" must give the same answer.

---

## Appendix A — `big-bang` as an instance

| abstract                | `big-bang`                                                       |
| ----------------------- | ---------------------------------------------------------------- |
| contracts               | `src/core/base_{preprocessor,dataset,task,method,loss,visualizer,results}.py` |
| registry / discovery    | `src/core/registry.py`, `src/core/discovery.py`                   |
| capabilities            | `src/methods/capabilities.py`                                     |
| sample / pair datasets  | `src/dataset/MetaDataset.py`, `src/dataset/PairDataset.py`         |
| preprocessing stages    | `src/preprocess.py` (one class per modality)                       |
| index cache             | `src/lib/dataset_index.py` (msgpack)                               |
| config loader           | `src/lib/config.py` (OmegaConf, `defaults:` + `_self_` + dotlist)   |
| CLI                     | `src/cli.py` (typer, console script `bigbang`)                     |

Modalities implemented: `meta`, `rgb`, `mask`, `depth`, `normals`, `mesh`,
`template_mesh`, `nocs`, `novum_kp`, `parts`, `text`, `features`, `pose_pred`,
`pairs`. Variant-keyed ones: `mask`, `mesh`, `nocs`, `novum_kp`, `template_mesh`,
`features`, `parts`, `text`.

Tasks: `corr_2d2d`, `corr_2d3d`, `corr_3d3d`, `pose_eval`, `segmentation`,
`deformation`, plus `example` as the executable contract.

**Known drift, as a cautionary example.** The set of variant-keyed modalities is
written out three separate times in `big-bang` — twice in
`core/base_preprocessor.py` and once as `variant_map` in `core/base_dataset.py` —
and the memberships do not match (`template_mesh` appears in one and not the
others). This is exactly the failure rule 6 exists to prevent: the fix is one
declared set, referenced everywhere.

Other project-specific leaks worth knowing about if you copy from it:
`get_sam3d_scale` / `get_sam3d_rotation` on the preprocessor base; the
`sam3d`/`gt` projection constants and the PyTorch3D↔OpenCV matrix in the
visualizer base; `accuracy_curve` / `auc_normalized` on the reporter base (metric
helpers, not part of the contract); and `typer.BadParameter` raised from
`core/base_task.py`, which couples the contracts to the CLI framework.

## Appendix B — worked path

A masked RGB frame of a car in the SPair-71k test split:

```
<root>/meta/frames_processed/test/car/2008_000052.yaml
  modalities.rgb.rpath          = rgb/test/meta/car/2008_000052.jpg
  modalities.mask.sam3.rpath    = mask/test/sam3/car/2008_000052.png
  modalities.features.dino_img  = {rpath: features/test/dino_img/car/2008_000052.pt,
                                   model: dinov2_vitb14, layer: 11, image_size: 840}
```

Read path: task declares `["rgb", "mask"]` → dataset built with those modalities
and `mask_type: sam3` → for each sample, metadata is read (from the msgpack index
when fresh) → `rpath` resolved against `<root>` → loader table decodes → sample
dict `{rgb: PIL.Image, mask: ndarray, category: "car", name: "2008_000052"}`.

## Appendix C — worked video dataset (CO3D)

CO3D is the canonical shape of a video dataset: category → sequence → frames,
with per-frame cameras and one point cloud per capture. ~19k sequences, ~1.5M
frames, ~50 categories.

**Raw source**, untouched and read-only:

```
data/co3d/
├── category_to_subset_name_list.json
└── hydrant/
    ├── frame_annotations.jgz          per-frame paths + cameras
    ├── sequence_annotations.jgz       per-sequence point cloud + quality
    ├── set_lists/  eval_batches/      official splits
    └── 167_18184_34441/
        ├── images/       frame000001.jpg
        ├── masks/        frame000001.png
        ├── depths/       frame000001.jpg.geometric.png
        └── depth_masks/  frame000001.png
```

**After preprocessing.** The `meta` stage reads the two annotation archives once
per category and writes one file per sequence; each modality stage then fills in
payloads and records:

```
<root>/meta/sequences/train/hydrant/167_18184_34441.yaml
  name: 167_18184_34441
  category: hydrant
  subset: train
  modalities:
    point_cloud: {rpath: point_cloud/train/hydrant/167_18184_34441.ply, processed: true}
  frames:
    - name: frame000001
      camera: {R: [...], T: [...], focal: [...]}          # per-frame annotation
      modalities:
        rgb:   {rpath: rgb/train/hydrant/167_18184_34441/frame000001.jpg,   processed: true}
        mask:  {gt: {rpath: mask/train/gt/hydrant/167_18184_34441/frame000001.png, processed: true}}
        depth: {gt: {rpath: depth/train/gt/hydrant/167_18184_34441/frame000001.png, processed: true}}
    - name: frame000002
      ...
```

Note the three payload forms side by side: `point_cloud` at sequence level
(`…/<category>/<sequence>.ply`), `rgb` at frame level with the sequence as a
directory, and `mask` the same with a variant folder inserted.

**Config, in full** — every video-specific decision is these few lines:

```yaml
dataset:
  root_dir: /path/to/CO3D_preprocessed
  kinds:
    sample: video_frame        # existing still-image tasks run unchanged
    sequence: sequence         # clip-level tasks get whole captures
  mask_type: gt
  clip_length: 8               # SequenceDataset only
  clip_stride: 4
  frame_sampling: window
  frame_stride: 5              # video_frame only: CO3D views are near-duplicates

preprocess:
  meta:  {stage: co3d_meta, source: annotations, splits_from: set_lists}
  rgb:   {stage: rgb_video}    # same work as the still stage, sequence iteration
  mask:  {stage: mask_video, variant: gt}
  point_cloud: {stage: co3d_point_cloud, max_points: 200000}
  pairs:
    sampling:
      levels: [intra_sequence, cross_sequence]
      min_frame_gap: 10        # adjacent views are nearly identical
```

**What this buys.** A segmentation task written years earlier for still images —
`required_modalities = ["rgb", "mask"]`, `dataset_kind = "sample"` — runs on CO3D
with no code change at all: `kinds.sample: video_frame` flattens the sequences,
and each sample arrives with `sequence` attached in case the task wants it. A
multi-view consistency task instead declares `dataset_kind = "sequence"` and
receives whole clips with their point cloud. Both read the same files.

**The trap to avoid.** CO3D sequences are ~100–200 views of one object along a
smooth camera path, so consecutive frames are near-duplicates. Counting them as
independent samples inflates dataset size without adding information, and — if
sequences straddle a split — leaks near-identical images between train and test.
Split by **sequence**, never by frame, and use `frame_stride` to subsample: it
costs almost no diversity and divides epoch time.

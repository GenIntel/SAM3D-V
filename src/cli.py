"""
The single entry point.

Every verb is config-driven: flags carry only run-shape (sharding, force,
verbosity) and ``--set`` carries everything else, so a run is fully described by
"config name + overrides" — which is exactly what goes into a job script or a
paper appendix.

The ``list-*`` commands read the registries directly, so they cannot go out of
date; they print each class's first docstring line, which makes a one-line class
docstring load-bearing documentation.

This module is the **only** place allowed to know about the CLI framework:
``core`` raises project exceptions, and they are translated here.
"""

import sys
from pathlib import Path

import typer

# `src/` is the import root (flat imports: `from core... import ...`), matching
# the [tool.setuptools] package-dir = {"" = "src"} convention in pyproject.toml.
sys.path.insert(0, str(Path(__file__).parent))

from core.discovery import load_all_registries
from core.errors import FrameworkError

app = typer.Typer(name="sam3dv", help="dataset preprocessing, tasks, training and reporting")

# Populate every registry via import side effects before dispatch. Tolerant by
# design: a project without visualizers yet still gets a working CLI.
_LOAD_ERRORS = load_all_registries()

from core.base_dataset import DATASETS  # noqa: E402
from core.base_loss import LOSSES  # noqa: E402
from core.base_method import METHODS  # noqa: E402
from core.base_preprocessor import PREPROCESSORS  # noqa: E402
from core.base_results import RESULTS  # noqa: E402
from core.base_task import TASKS  # noqa: E402
from core.modalities import MODALITIES  # noqa: E402
from lib.config import ConfigLoader  # noqa: E402


def _config_dir() -> Path:
    """Locate ``config/``: env var, then repo-relative, then the working directory.

    The repo-relative guess holds for a checkout and for an editable install
    (``uv pip install -e .``); a non-editable install puts this module in
    site-packages, where it does not — so ``SAM3DV_CONFIG_DIR`` and the CWD
    fallback are the ones that matter there.
    """
    import os

    env = os.environ.get("SAM3DV_CONFIG_DIR")
    candidates = [Path(env)] if env else []
    candidates += [Path(__file__).resolve().parents[1] / "config", Path.cwd() / "config"]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[-1]


CONFIG_DIR = _config_dir()


# ── helpers ──────────────────────────────────────────────────────────────────


def _load_cfg(config: str, overrides: list[str] | None, config_dir: str | None = None):
    try:
        return ConfigLoader(config_dir=str(config_dir or CONFIG_DIR)).load(
            config, overrides=list(overrides or [])
        )
    except FrameworkError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)


#: Shared option: point the CLI at a config tree outside the source checkout.
#: Required for a non-editable install (where `config/` is not next to the code)
#: and for tests, which must never generate files into the repo's own config/.
CONFIG_DIR_OPT = typer.Option(
    None,
    "--config-dir",
    help="Directory holding the config tree (default: $SAM3DV_CONFIG_DIR, else <repo>/config)",
)


def _print_registry(title: str, reg) -> None:
    typer.echo(f"{title}\n")
    for name, cls in sorted(reg.list().items()):
        doc = (cls.__doc__ or "No description").strip().split("\n")[0]
        typer.echo(f"  • {name}: {doc}")


# ── verbs ────────────────────────────────────────────────────────────────────


@app.command()
def preprocess(
    config: str = typer.Option(
        ..., "-c", "--config", help="Dataset config, e.g. 'datasets/example'"
    ),
    modality: list[str] = typer.Option(
        None, "-m", "--modality", help="Modality/-ies to produce (default: all declared)"
    ),
    subset: list[str] = typer.Option(
        None, "-s", "--subset", help="Subset(s) to process (repeatable)"
    ),
    force: bool = typer.Option(
        False, "--force", help="Reprocess samples already flagged processed"
    ),
    categories: list[str] = typer.Option(None, "--category", help="Restrict to these categories"),
    start_idx: int = typer.Option(0, "--start", help="Shard start (inclusive)"),
    end_idx: int = typer.Option(-1, "--end", help="Shard end (exclusive; -1 = to the end)"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Produce modalities for a dataset (idempotent, shardable)."""
    from preprocess.runner import run_stages, stage_for

    cfg = _load_cfg(config, set_overrides, config_dir)
    # "Runnable" must be decided the same way `run_stages` validates it: resolve
    # the modality to its configured stage, then check the registry. Testing the
    # modality name against the stage registry directly would drop any modality
    # whose only producer is registered under a different name (a video stage).
    mods = (
        list(modality)
        if modality
        else [m for m in MODALITIES.names() if stage_for(m, cfg) in PREPROCESSORS]
    )
    subsets = list(subset) if subset else list(getattr(cfg.dataset, "subsets", None) or ["train"])
    try:
        counts = run_stages(
            mods,
            cfg,
            subsets=subsets,
            force=force,
            categories=list(categories) if categories else None,
            start_idx=start_idx,
            end_idx=end_idx,
        )
    except FrameworkError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    for key, n in counts.items():
        typer.echo(f"  {key}: {n} sample(s)")


@app.command()
def infer(
    config: str = typer.Option(..., "-c", "--config", help="Task config, e.g. 'tasks/flip'"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Run the configured tasks, write their records, and optionally report."""
    from omegaconf import OmegaConf

    cfg = _load_cfg(config, set_overrides, config_dir)
    entries = getattr(getattr(cfg, "inference", None), "tasks", None) or []
    if not entries:
        typer.echo("error: config has no 'inference.tasks'", err=True)
        raise typer.Exit(code=1)
    subset = getattr(cfg.inference, "subset", None)

    for entry in entries:
        entry = (
            OmegaConf.to_container(entry, resolve=True)
            if OmegaConf.is_config(entry)
            else ({"name": entry} if isinstance(entry, str) else dict(entry))
        )
        name = entry.pop("name", None)
        if not name:
            typer.echo("error: an inference.tasks entry has no 'name'", err=True)
            raise typer.Exit(code=1)

        # Normalise the two spellings into one. Tasks read `tasks.<name>.*`
        # (where the -m flag also lands), so the rest of an `inference.tasks`
        # entry — crucially its `methods:` list — has to be merged in there.
        # Reading only the name silently ran the default method instead.
        cfg = OmegaConf.merge(cfg, OmegaConf.create({"tasks": {name: entry}}))

        try:
            task = TASKS.from_config(name, cfg)
            result = task.run(cfg, subset=subset)
        except FrameworkError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"[{name}] {result}")

        if bool(getattr(cfg.inference, "report", False)):
            opts = getattr(cfg.inference, "report_opts", None)
            opts = OmegaConf.to_container(opts, resolve=True) if opts else {}
            _report(name, cfg, out_dir=getattr(cfg.inference, "output_dir", None), **opts)


def _report(task: str, cfg, out_dir=None, **opts) -> list[Path]:
    """Turn a task's stored records into figures and tables."""
    from core.layout import Layout

    if task not in RESULTS:
        typer.echo(f"  (no reporter registered for task {task!r}; records only)")
        return []
    layout = Layout.from_config(cfg)
    records = layout.eval_dir(RESULTS.get(task).records or task)
    paths = sorted(records.glob("*.json"))
    if not paths:
        typer.echo(f"  (no records under {records})")
        return []
    written = RESULTS.from_config(task, cfg).report(
        paths, Path(out_dir) if out_dir else layout.eval_dir(task) / "report", **opts
    )
    for p in written:
        typer.echo(f"  wrote {p}")
    return written


@app.command()
def train(
    config: str = typer.Option(
        ..., "-c", "--config", help="Training config, e.g. 'training/example'"
    ),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Train a method against the losses listed in the config."""
    cfg = _load_cfg(config, set_overrides, config_dir)
    if not hasattr(cfg, "training"):
        typer.echo("error: config has no 'training' section", err=True)
        raise typer.Exit(code=1)
    typer.echo(
        "No training pipeline in this template — implement `src/train.py:run_training(cfg)`.\n"
        "It should: build the method, build each declared loss, union their\n"
        "`target_modalities` into the dataset's modality list, and sum\n"
        "`loss.weight_at(epoch) * loss(pred, sample)`."
    )
    raise typer.Exit(code=1)


@app.command()
def results(
    task: str = typer.Argument(..., help="Task whose records to report on"),
    config: str = typer.Option(..., "-c", "--config", help="Config naming the dataset root"),
    out_dir: str | None = typer.Option(
        None, "--out-dir", help="Default: <root>/eval/<task>/report"
    ),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Turn a task's stored records into figures and tables."""
    cfg = _load_cfg(config, set_overrides, config_dir)
    if not _report(task, cfg, out_dir=out_dir):
        raise typer.Exit(code=1)


@app.command()
def download(
    config: str = typer.Option(..., "-c", "--config", help="Dataset config, e.g. 'datasets/co3d'"),
    list_categories: bool = typer.Option(
        False, "--list", help="Print the available categories and stop"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the prepared command and stop"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Fetch the raw dataset into `dataset.raw_dir`, CO3D by its upstream downloader."""
    from core.config_utils import section
    from lib.co3d_download import available_categories, download_co3d, fetch_sequences

    cfg = _load_cfg(config, set_overrides, config_dir)
    data = section(cfg, "dataset")
    options = dict(data.get("download") or {})
    repo = options.pop("repo", "co3d")
    mode = options.pop("mode", "categories")

    per_category = options.pop("per_category", 10)
    skip = options.pop("skip", None)
    workers = options.pop("workers", None)

    if list_categories:
        for name in available_categories(repo, options.get("single_sequence_subset", True)):
            typer.echo(f"  {name}")
        return

    try:
        if mode == "sequences":
            picked = fetch_sequences(
                repo,
                data["raw_dir"],
                data.get("categories") or [],
                per_category=per_category,
                skip=skip,
                **({"workers": workers} if workers else {}),
                dry_run=dry_run,
                echo=typer.echo,
            )
            typer.echo(f"  {sum(len(v) for v in picked.values())} sequence(s) over {len(picked)}")
            return
        command = download_co3d(
            repo, data["raw_dir"], categories=data.get("categories"), dry_run=dry_run, **options
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1)
    typer.echo("  " + " ".join(command) if dry_run else "  download complete")


# ── introspection ────────────────────────────────────────────────────────────


@app.command("list-modalities")
def list_modalities():
    """List declared modalities: level, variant policy, inputs and producers."""
    typer.echo("Declared modalities:\n")
    typer.echo(
        "  (stage(s) lists every registered producer, not the one a given\n"
        "   dataset uses — that is chosen by `preprocess.<modality>.stage`)\n"
    )
    for name, spec in sorted(MODALITIES.list().items()):
        kind = "variant-keyed" if spec.variant_keyed else "flat"
        stages = sorted(n for n, cls in PREPROCESSORS.list().items() if (cls.produces or n) == name)
        requires = ", ".join(spec.requires) or "—"
        typer.echo(
            f"  • {name} [{spec.level}, {kind}] requires: {requires}  "
            f"stage(s): {', '.join(stages) or '—'}"
        )
        if spec.description:
            typer.echo(f"      {spec.description}")
    # A stage producing an undeclared modality would be invisible to the runner
    # and treated as flat/frame-level by the metadata writer — surface it.
    undeclared = sorted(
        {
            (cls.produces or n)
            for n, cls in PREPROCESSORS.list().items()
            if (cls.produces or n) not in MODALITIES
        }
    )
    if undeclared:
        typer.echo(
            f"\n  warning: stage(s) produce modalities not declared in "
            f"src/declarations.py: {undeclared}"
        )


@app.command("list-datasets")
def list_datasets():
    """List available dataset shapes."""
    _print_registry("Available datasets:", DATASETS)


@app.command("list-tasks")
def list_tasks():
    """List available tasks and the modalities each needs."""
    typer.echo("Available tasks:\n")
    for name, cls in sorted(TASKS.list().items()):
        doc = (cls.__doc__ or "No description").strip().split("\n")[0]
        mods = ", ".join(cls.required_modalities) or "—"
        typer.echo(f"  • {name}: {doc}  [modalities: {mods}; dataset: {cls.dataset_kind}]")


@app.command("list-methods")
def list_methods():
    """List available methods and the tasks each can solve."""
    typer.echo("Available methods:\n")
    for name, cls in sorted(METHODS.list().items()):
        doc = (cls.__doc__ or "No description").strip().split("\n")[0]
        tasks = ", ".join(cls.supported_tasks) or "—"
        typer.echo(f"  • {name}: {doc}  [solves: {tasks}]")


@app.command("list-losses")
def list_losses():
    """List available losses and the capability each supervises."""
    typer.echo("Available losses:\n")
    for name, cls in sorted(LOSSES.list().items()):
        doc = (cls.__doc__ or "No description").strip().split("\n")[0]
        typer.echo(f"  • {name}: {doc}  [capability: {cls.capability or '—'}]")


@app.command("list-results")
def list_results():
    """List available results reporters."""
    _print_registry("Available results reporters:", RESULTS)


config_app = typer.Typer(help="Inspect and validate configs before spending a GPU hour on them.")
app.add_typer(config_app, name="config")


@config_app.command("print")
def config_print(
    config: str = typer.Option(..., "-c", "--config"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Print the fully composed and resolved config — what will actually run."""
    from omegaconf import OmegaConf

    typer.echo(OmegaConf.to_yaml(_load_cfg(config, set_overrides, config_dir)))


@config_app.command("validate")
def config_validate(
    config: str = typer.Option(..., "-c", "--config"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Construct every component the config names, without running anything.

    Catches the mistakes that otherwise surface an hour into a job, or never:
    misspelled keys, unknown stage/method/loss/task names, a method that does not
    support the task it is listed under.
    """
    from core.config_utils import section
    from preprocess.runner import stage_for

    cfg = _load_cfg(config, set_overrides, config_dir)
    problems: list[str] = []
    checked = 0

    def _try(what: str, fn):
        nonlocal checked
        checked += 1
        try:
            fn()
        except FrameworkError as e:
            problems.append(f"{what}: {e}")
        except Exception as e:  # noqa: BLE001 — report, don't crash the validator
            problems.append(f"{what}: {e.__class__.__name__}: {e}")

    for modality in section(cfg, "preprocess"):
        stage = stage_for(modality, cfg)
        if stage not in PREPROCESSORS:
            problems.append(f"preprocess.{modality}: unknown stage {stage!r}")
            continue
        _try(
            f"preprocess.{modality}",
            lambda s=stage: PREPROCESSORS.from_config(s, cfg, subset="__validate__"),
        )

    for name in section(cfg, "methods"):
        if name not in METHODS:
            problems.append(f"methods.{name}: not registered")
            continue
        _try(f"methods.{name}", lambda n=name: METHODS.from_config(n, cfg))

    for entry in getattr(getattr(cfg, "inference", None), "tasks", None) or []:
        name = entry.get("name") if hasattr(entry, "get") else str(entry)
        if name not in TASKS:
            problems.append(f"inference task {name!r}: not registered")
            continue
        TASKS.from_config(name, cfg)
        wanted = list(entry.get("methods") or []) if hasattr(entry, "get") else []
        for m in wanted:
            if m not in METHODS:
                problems.append(f"inference task {name!r}: unknown method {m!r}")
            else:
                checked += 1
                obj = METHODS.from_config(m, cfg)
                if not obj.supports(name):
                    problems.append(f"method {m!r} does not support task {name!r}")

    for entry in getattr(getattr(cfg, "training", None), "losses", None) or []:
        lname = entry.get("name") if hasattr(entry, "get") else str(entry)
        if lname not in LOSSES:
            problems.append(f"training loss {lname!r}: not registered")
        else:
            _try(f"training loss {lname!r}", lambda e=entry, n=lname: LOSSES.from_config(n, e))

    for p in problems:
        typer.echo(f"  FAIL  {p}", err=True)
    typer.echo(f"{checked} component(s) checked, {len(problems)} problem(s).")
    raise typer.Exit(code=1 if problems else 0)


data_app = typer.Typer(help="Inspect a dataset root on disk.")
app.add_typer(data_app, name="data")


@data_app.command("validate")
def data_validate(
    config: str = typer.Option(..., "-c", "--config"),
    subset: list[str] = typer.Option(None, "-s", "--subset"),
    set_overrides: list[str] = typer.Option(None, "--set", help="Config override, repeatable"),
    config_dir: str | None = CONFIG_DIR_OPT,
):
    """Report what exists on disk and how far preprocessing got, per category.

    A dataset length alone cannot tell you whether preprocessing finished; this
    can, because it counts both metadata trees.
    """
    from core.enumeration import progress
    from core.layout import Layout
    from core.modalities import LEVEL_FRAME, LEVEL_SEQUENCE

    cfg = _load_cfg(config, set_overrides, config_dir)
    layout = Layout.from_config(cfg)
    typer.echo(f"root: {layout.root}")
    subsets = list(subset) if subset else list(getattr(cfg.dataset, "subsets", None) or ["train"])

    total = 0
    for level in (LEVEL_FRAME, LEVEL_SEQUENCE):
        if not layout.has_level(level):
            continue
        for sub in subsets:
            rows = progress(layout, sub, level)
            if not rows:
                continue
            typer.echo(f"\n  {level} / {sub}")
            for category, counts in sorted(rows.items()):
                total += counts["total"]
                bar = "complete" if counts["processed"] == counts["total"] else "partial"
                typer.echo(
                    f"    {category:24s} {counts['processed']:>7}/{counts['total']:<7} {bar}"
                )
    if total == 0:
        typer.echo("  no metadata found", err=True)
        raise typer.Exit(code=1)


@app.command("doctor")
def doctor():
    """Report which plugin packages failed to import, and why."""
    failed = {k: v for k, v in _LOAD_ERRORS.items() if v is not None}
    for pkg in sorted(_LOAD_ERRORS):
        err = _LOAD_ERRORS[pkg]
        typer.echo(f"  {'FAIL' if err else ' ok '}  {pkg}" + (f"  — {err}" if err else ""))
    raise typer.Exit(code=1 if failed else 0)


if __name__ == "__main__":
    app()

"""
Registry discovery.

A class only exists in its registry once its module has been imported. This step
imports the plugin packages — **and every module inside them** — for their
registration side effects, before the CLI dispatches.

Walking the package rather than relying on its ``__init__.py`` is what makes
"adding a component touches one file" literally true: drop
``tasks/my_task.py`` in and it is registered. Re-exporting it from
``tasks/__init__.py`` is then optional, and only for import ergonomics.

Discovery is deliberately **tolerant**, per module: a project with no visualizers
yet, or one whose ``methods`` package needs an optional dependency, must not have
every command die on import. Failures are collected and reported by
``<cli> doctor``; ``strict=True`` turns them back into errors for tests and CI.
"""
import importlib
import pkgutil
import warnings
from typing import Dict, Optional, Sequence

#: Packages whose modules register components. Order matters only where one
#: package imports another at module scope (methods before tasks, typically).
PLUGIN_PACKAGES = (
    "declarations",  # MODALITIES.declare      — the modality declaration (first!)
    "preprocess",    # @PREPROCESSORS.register — modality producers
    "dataset",       # @DATASETS.register      — sample servers
    "methods",       # @METHODS.register       — models
    "losses",        # @LOSSES.register        — supervision
    "tasks",         # @TASKS.register         — evaluations
    "reporters",     # @RESULTS.register       — quantitative output
)


def _submodules(package) -> Sequence[str]:
    """Importable module names inside ``package`` (non-recursive, skipping ``_*``)."""
    path = getattr(package, "__path__", None)
    if path is None:  # a plain module, not a package
        return ()
    return tuple(f"{package.__name__}.{m.name}"
                 for m in pkgutil.iter_modules(path)
                 if not m.name.startswith("_"))


def load_all_registries(packages: Optional[Sequence[str]] = None,
                        strict: bool = False) -> Dict[str, Optional[BaseException]]:
    """Import every plugin package and its modules (idempotent).

    Returns ``{module: None | exception}``. With ``strict``, the first failure is
    re-raised instead.
    """
    results: Dict[str, Optional[BaseException]] = {}

    def _import(name: str) -> Optional[object]:
        try:
            mod = importlib.import_module(name)
            results[name] = None
            return mod
        except Exception as exc:  # noqa: BLE001 — a plugin may fail for any reason
            if strict:
                raise
            results[name] = exc
            warnings.warn(f"{name!r} not loaded: {exc.__class__.__name__}: {exc}")
            return None

    for pkg_name in packages or PLUGIN_PACKAGES:
        pkg = _import(pkg_name)
        if pkg is None:
            continue
        for mod_name in _submodules(pkg):
            if mod_name not in results:
                _import(mod_name)
    return results

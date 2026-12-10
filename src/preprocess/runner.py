"""
The preprocessing runner: resolve the stage DAG, then run stages.

Stage order comes from the declared ``requires`` of each modality
(:data:`core.modalities.MODALITIES`), not from a hand-maintained list, and a
stage whose inputs are undeclared fails loudly instead of producing garbage.

After a producing stage runs, any derived cache over the metadata must be
rebuilt — per-directory freshness stamps do not detect the in-place metadata
edits a stage performs (see ``docs/ARCHITECTURE.md`` §1.7).
"""

from typing import Any

from core.base_preprocessor import PREPROCESSORS
from core.config_utils import section
from core.errors import ContractError
from core.modalities import MODALITIES


def stage_for(modality: str, cfg) -> str:
    """Which registered stage produces ``modality`` for this dataset.

    Defaults to the stage of the same name; ``preprocess.<modality>.stage``
    overrides it. That hook is what lets one modality have two producers — a
    still-image stage and a video stage doing identical work over different
    metadata trees — without either of them owning the modality's name.
    """
    return section(cfg, "preprocess", modality).get("stage", modality)


def run_stage(modality: str, cfg, **common) -> int:
    """Build and run the stage that produces ``modality``; returns units done."""
    pre = PREPROCESSORS.from_config(stage_for(modality, cfg), cfg, **common)
    return pre.preprocess()


def run_stages(
    modalities: list[str], cfg, *, subsets: list[str] | None = None, **common
) -> dict[str, Any]:
    """Run several stages in dependency order over the requested subsets.

    Returns ``{"<subset>/<modality>": <count>}``. Stages are independent per
    subset, so this loop is the natural place to shard across cluster jobs.
    """
    ordered = MODALITIES.resolution_order(list(modalities))
    unknown = [m for m in ordered if stage_for(m, cfg) not in PREPROCESSORS]
    if unknown:
        raise ContractError(
            f"no preprocessor registered for modality/-ies {unknown}. "
            f"Known stages: {PREPROCESSORS.names()}"
        )
    # Prerequisites outside this run are expected to exist already; the stages
    # verify that per sample and skip what is not ready.
    outside = sorted({dep for m in ordered for dep in MODALITIES.requires(m)} - set(ordered))
    if outside:
        print(f"  (assuming already produced: {', '.join(outside)})")

    subsets = subsets or [common.get("subset")]
    results: dict[str, Any] = {}
    for subset in subsets:
        for modality in ordered:
            kwargs = {**common, "subset": subset}
            results[f"{subset}/{modality}"] = run_stage(modality, cfg, **kwargs)
        # TODO(project): rebuild the metadata index for `subset` here.
    return results

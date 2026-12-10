"""
Hierarchical configuration loading (OmegaConf).

An experiment config **composes** the reusable ones rather than restating them::

    defaults:
      - datasets/<dataset>
      - methods/<method>
      - _self_          # where this file's own keys land in the merge order

    training:
      ...

The merge is layered and ordered; ``_self_`` marks the position of the current
file's content, so it can override a default or be overridden by one.
Command-line overrides in dotted notation (``training.epochs=20``) apply last,
which is what makes sweeps and smoke tests possible without editing files.

Always save the fully-resolved config next to every checkpoint and result: a
result whose exact configuration cannot be recovered is not reproducible, and
"the file in git at that commit" stops being sufficient the moment overrides
exist.
"""
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig, OmegaConf


class ConfigLoader:
    """Load, compose and override configs rooted at one config directory."""

    def __init__(self, config_dir: Optional[str] = None):
        if config_dir is None:
            config_dir = Path(__file__).resolve().parents[2] / "config"
        self.config_dir = Path(config_dir)
        if not self.config_dir.exists():
            from core.errors import ConfigError
            raise ConfigError(f"config directory not found: {self.config_dir}")

    def load(self, config_name: str, overrides: Optional[List[str]] = None,
             resolve: bool = True) -> DictConfig:
        """Load ``<config_dir>/<config_name>.yaml`` with defaults and overrides."""
        from core.errors import ConfigError

        path = self.config_dir / f"{config_name.replace('.yaml', '')}.yaml"
        if not path.exists():
            raise ConfigError(f"config file not found: {path}")

        cfg = OmegaConf.load(path)
        if "defaults" in cfg:
            cfg = self._compose(cfg)
        if overrides:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
        if resolve:
            OmegaConf.resolve(cfg)
        return cfg

    def _compose(self, cfg: DictConfig) -> DictConfig:
        """Merge the ``defaults:`` list, honouring the ``_self_`` position."""
        defaults = cfg.pop("defaults", [])
        own = cfg.copy()
        merged = OmegaConf.create({})
        saw_self = False

        for entry in defaults:
            if entry == "_self_":
                merged = OmegaConf.merge(merged, own)
                saw_self = True
            elif isinstance(entry, str):
                merged = OmegaConf.merge(merged, self._load_default(entry))
            elif isinstance(entry, dict):
                for key, value in entry.items():
                    if value is None:
                        continue
                    nested = OmegaConf.create({key: self._load_default(f"{key}/{value}")})
                    merged = OmegaConf.merge(merged, nested)

        if not saw_self:  # no explicit marker: own keys win
            merged = OmegaConf.merge(merged, own)
        return merged

    def _load_default(self, rel: str) -> DictConfig:
        from core.errors import ConfigError

        path = self.config_dir / f"{rel.lstrip('/')}.yaml"
        if not path.exists():
            raise ConfigError(f"default config not found: {path}")
        cfg = OmegaConf.load(path)
        return self._compose(cfg) if "defaults" in cfg else cfg

    @staticmethod
    def save(cfg: DictConfig, out_path) -> Path:
        """Persist a resolved config (provenance for a checkpoint or a result)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            OmegaConf.save(cfg, f)
        return out_path


def load_config(config_name: str, config_dir: Optional[str] = None,
                overrides: Optional[List[str]] = None) -> DictConfig:
    """Convenience wrapper around :class:`ConfigLoader`."""
    return ConfigLoader(config_dir).load(config_name, overrides=overrides)

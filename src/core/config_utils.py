"""
Small helpers shared by every ``from_config`` implementation.

Config nodes reach the base classes as OmegaConf ``DictConfig``, plain dicts, or
attribute objects depending on the caller. These helpers normalise all three so
no base class has to care.
"""
import inspect
from typing import Any, Callable, Dict, Iterable, List, Set, Tuple, Type


def as_dict(node: Any) -> Dict[str, Any]:
    """Best-effort conversion of a config node to a plain dict."""
    if node is None:
        return {}
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(node):
            return OmegaConf.to_container(node, resolve=True) or {}
    except ImportError:
        pass
    if isinstance(node, dict):
        return dict(node)
    try:
        return dict(node)
    except (TypeError, ValueError):
        return {k: v for k, v in vars(node).items() if not k.startswith("_")}


def getter(node: Any) -> Callable[..., Any]:
    """Uniform ``get(key, default)`` for an OmegaConf node / dict / object."""
    if node is None:
        return lambda key, default=None: default
    get = getattr(node, "get", None)
    if callable(get):
        return lambda key, default=None: get(key, default)
    return lambda key, default=None: getattr(node, key, default)


def section(cfg: Any, *path: str) -> Dict[str, Any]:
    """Return the nested config block at ``path`` as a dict ({} when absent).

    ``section(cfg, "preprocess", "rgb")`` -> ``cfg.preprocess.rgb``.
    """
    node = cfg
    for key in path:
        node = getter(node)(key, None)
        if node is None:
            return {}
    return as_dict(node)


_VAR_KINDS = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


def _named_params(func) -> Tuple[Set[str], bool]:
    """``(explicit parameter names, forwards **kwargs)`` for one ``__init__``."""
    sig = inspect.signature(func)
    named = {name for name, p in sig.parameters.items()
             if name != "self" and p.kind not in _VAR_KINDS}
    forwards = any(p.kind is inspect.Parameter.VAR_KEYWORD
                   for p in sig.parameters.values())
    return named, forwards


def declared_params(cls: Type) -> Set[str]:
    """Every keyword ``cls(...)`` genuinely accepts, following ``**kwargs`` upward.

    A subclass whose ``__init__`` ends in ``**kwargs`` passes them to ``super()``,
    so the base's parameters are part of its real signature — the MRO walk stops
    at the first ``__init__`` that does *not* forward, because nothing beyond it
    is reachable.

    What this deliberately does not do is treat ``**kwargs`` as "accepts
    anything". That is what turns a typo into silence: classes use it to swallow
    *shared* run parameters they do not need, not to opt out of validation.
    """
    names: Set[str] = set()
    for klass in inspect.getmro(cls):
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        own, forwards = _named_params(init)
        names |= own
        if not forwards:
            break
    return names


def accepted_kwargs(cls: Type, params: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Split ``params`` into ``(what cls accepts, what it does not)``.

    Returning the rejects rather than dropping them silently is the whole point:
    the caller decides whether an unknown key is a harmless shared parameter or a
    misspelling that would otherwise change nothing and be blamed on the model.
    """
    valid = declared_params(cls)
    kept = {k: v for k, v in params.items() if k in valid}
    dropped = [k for k in params if k not in valid]
    return kept, dropped


def build_kwargs(cls: Type, *layers: Dict[str, Any]) -> Dict[str, Any]:
    """Merge config layers left-to-right (later wins), then filter to ``__init__``.

    Lenient: unknown keys are dropped. Use for layers that are *shared* between
    components (a whole ``dataset`` block feeding several classes). For a
    component's own block, use :func:`strict_kwargs`.
    """
    merged: Dict[str, Any] = {}
    for layer in layers:
        if layer:
            merged.update(layer)
    valid = declared_params(cls)
    return {k: v for k, v in merged.items() if k in valid}


def strict_kwargs(cls: Type, own: Dict[str, Any], *layers: Dict[str, Any],
                  where: str = "config", ignore: Iterable[str] = ()) -> Dict[str, Any]:
    """Like :func:`build_kwargs`, but **reject** unknown keys in ``own``.

    ``own`` is the component's own config block — the one place where a key the
    class does not declare can only be a mistake. ``layers`` are shared run
    parameters and stay lenient.

    Without this, ``methods.example.contant: 9`` silently leaves ``constant`` at
    its default: the run proceeds, the number is wrong, and nothing in the logs
    says so.
    """
    from core.errors import ConfigError

    own = {k: v for k, v in (own or {}).items() if k not in set(ignore)}
    _, dropped = accepted_kwargs(cls, own)
    if dropped:
        known = sorted(declared_params(cls))
        raise ConfigError(
            f"unknown key(s) {sorted(dropped)} in {where}. "
            f"{cls.__name__} accepts: {known or '<none>'}")
    return build_kwargs(cls, own, *layers)

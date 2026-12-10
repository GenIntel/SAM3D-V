"""
Generic, decorator-based registry shared by every component kind.

This replaces hand-maintained ``name -> class`` dicts and per-name ``if/elif``
dispatch with a one-line ``@REGISTRY.register("name")`` decorator: adding a new
component requires no edit to any central dispatch, and ``list-*`` CLI commands
read the registries directly so they can never go out of date.

Example
-------
    TASKS = Registry("task")

    @TASKS.register("example")
    class ExampleTask(BaseTask):
        ...

    cls = TASKS.get("example")            # -> ExampleTask
    obj = TASKS.from_config("example", cfg)  # -> ExampleTask.from_config(cfg)
"""
from typing import Any, Callable, Dict, List, Type

from core.errors import RegistryError


class Registry:
    """A ``name -> class`` registry with a class-decorator registration API.

    Args:
        kind: Human-readable category (``"task"``, ``"loss"``, …) used only in
            error messages.
    """

    def __init__(self, kind: str):
        self._kind = kind
        self._classes: Dict[str, Type] = {}

    # ── registration ─────────────────────────────────────────────────────────

    def register(self, name: str, *aliases: str) -> Callable[[Type], Type]:
        """Class decorator registering ``cls`` under ``name`` (plus aliases).

        Sets ``cls.name = name`` (aliases never override the canonical name) and
        raises :class:`RegistryError` if a *different* class already holds one of
        the given names. Re-registering the same class is a no-op, so module
        re-import during interactive work is harmless.
        """
        names = (name, *aliases)

        def deco(cls: Type) -> Type:
            for n in names:
                existing = self._classes.get(n)
                if existing is not None and existing is not cls:
                    raise RegistryError(
                        f"duplicate {self._kind} name {n!r}: "
                        f"{existing.__name__} vs {cls.__name__}"
                    )
                self._classes[n] = cls
            cls.name = name
            return cls

        return deco

    # ── lookup ───────────────────────────────────────────────────────────────

    def get(self, name: str) -> Type:
        """Return the class registered under ``name``, or raise RegistryError."""
        try:
            return self._classes[name]
        except KeyError:
            raise RegistryError(
                f"unknown {self._kind} {name!r}. Known: {', '.join(self.names()) or '<none>'}"
            )

    def __contains__(self, name: str) -> bool:
        return name in self._classes

    def __len__(self) -> int:
        return len(set(self._classes.values()))

    def names(self) -> List[str]:
        """Sorted, de-duplicated registered names (aliases included)."""
        return sorted(set(self._classes))

    def list(self) -> Dict[str, Type]:
        """A copy of the ``name -> class`` mapping (for ``list-*`` commands)."""
        return dict(self._classes)

    # ── construction ─────────────────────────────────────────────────────────

    def build(self, name: str, **kwargs: Any) -> Any:
        """Instantiate the registered class directly with ``**kwargs``."""
        return self.get(name)(**kwargs)

    def from_config(self, name: str, cfg: Any, **common: Any) -> Any:
        """Instantiate via the class's own ``from_config`` factory.

        Every registered class is expected to expose
        ``from_config(cls, cfg, **common)``; the base classes in this package all
        provide a signature-introspecting default.
        """
        cls = self.get(name)
        if not hasattr(cls, "from_config"):
            raise RegistryError(
                f"{self._kind} {name!r} ({cls.__name__}) has no from_config()"
            )
        return cls.from_config(cfg, **common)

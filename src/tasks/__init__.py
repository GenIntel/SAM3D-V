"""Tasks — the operations to be evaluated.

Every module in this package is imported by :func:`core.discovery.load_all_registries`,
so a task is registered by the mere existence of its file — no edit here.

A task owns the semantics of its evaluation (frames, units, metric); the typed
interface it expects from methods lives in :mod:`methods.capabilities`.
"""

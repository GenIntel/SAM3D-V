"""Pure helpers with no framework knowledge.

Rule: ``lib`` never imports from ``core`` or from a plugin package (the two
lazy ``core.errors`` imports inside functions here are the deliberate exception —
they raise, they do not couple). Geometry, matching, metrics, IO and config
loading go here; base classes define contracts, not utilities.
"""

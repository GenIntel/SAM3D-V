"""
Framework exception types.

``core`` must stay free of the CLI framework: validation errors raised here are
plain project exceptions, and the CLI boundary (``cli.py``) translates them into
whatever its argument parser wants. Otherwise every library consumer of this
package inherits a dependency on the CLI.
"""


class FrameworkError(Exception):
    """Base class for every error this framework raises deliberately."""


class RegistryError(FrameworkError, KeyError):
    """Unknown or duplicate registry name."""


class ConfigError(FrameworkError):
    """Malformed, missing or contradictory configuration."""


class ContractError(FrameworkError):
    """A component violated the contract its base class declares.

    Examples: a method that does not implement the capability of a task it
    claims to support; a preprocessor whose required modalities are missing.
    """


class DataError(FrameworkError):
    """The dataset on disk is missing, incomplete or inconsistent."""

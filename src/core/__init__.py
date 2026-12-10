"""Core framework: the abstract contracts, the registries, and the layout.

This package is the stable part; everything under ``preprocess/``, ``dataset/``,
``methods/``, ``losses/``, ``tasks/``, ``visualizers/`` and ``reporters/`` is a
directory of interchangeable plugins built on it.

``core`` must not import the CLI framework (errors are project exceptions,
translated at the CLI boundary) and ``lib`` must not import ``core``.

Public surface::

    Registry, RegistryError, FrameworkError, ConfigError, ContractError, DataError
    Layout                             on-disk path conventions
    MODALITIES, ModalitySpec           the modality declaration
    meta                               metadata read/write
    BasePreprocessor, PREPROCESSORS
    BaseDataset,      DATASETS
    BaseTask,         TASKS
    BaseMethod,       METHODS
    BaseLoss,         LOSSES
    BaseVisualizer,   VISUALIZERS
    BaseResults,      RESULTS
    load_all_registries
"""
from core.registry import Registry
from core.errors import (ConfigError, ContractError, DataError, FrameworkError,
                         RegistryError)
from core.layout import Layout
from core.modalities import (LEVEL_FRAME, LEVEL_SEQUENCE, LEVELS, MODALITIES,
                             ModalityRegistry, ModalitySpec)
from core import meta
from core.base_preprocessor import (BasePreprocessor, BaseSequencePreprocessor,
                                    PREPROCESSORS)
from core.base_dataset import BaseDataset, DATASETS, ModalityLoaderMixin
from core.base_task import BaseTask, TASKS
from core.base_method import BaseMethod, METHODS
from core.base_loss import BaseLoss, LOSSES
from core.base_visualizer import BaseVisualizer, VizContext, VISUALIZERS
from core.base_results import BaseResults, RESULTS
from core.discovery import PLUGIN_PACKAGES, load_all_registries

__all__ = [
    "Registry", "RegistryError", "FrameworkError", "ConfigError", "ContractError",
    "DataError",
    "Layout", "MODALITIES", "ModalityRegistry", "ModalitySpec", "meta",
    "LEVEL_FRAME", "LEVEL_SEQUENCE", "LEVELS",
    "BasePreprocessor", "BaseSequencePreprocessor", "PREPROCESSORS",
    "BaseDataset", "DATASETS", "ModalityLoaderMixin",
    "BaseTask", "TASKS",
    "BaseMethod", "METHODS",
    "BaseLoss", "LOSSES",
    "BaseVisualizer", "VizContext", "VISUALIZERS",
    "BaseResults", "RESULTS",
    "PLUGIN_PACKAGES", "load_all_registries",
]

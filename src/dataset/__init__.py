"""Datasets — the read path from the on-disk layout to samples.

Importing this package registers the dataset shapes on
:data:`core.base_dataset.DATASETS`. A task picks a shape via
:attr:`~core.base_task.BaseTask.dataset_kind`, and the dataset config may remap
that shape to whichever concrete class matches how the data is stored
(``dataset.kinds.<shape>``).

Four shapes:

===============  ============================================================
``sample``       one item per still image        (``FrameDataset``)
``pair``         one item per relational record  (``PairDataset``)
``sequence``     one item per video / clip       (``SequenceDataset``)
``video_frame``  one item per frame of a video   (``VideoFrameDataset``)
===============  ============================================================

``video_frame`` is the adapter: it presents sequence-stored data in the
``sample`` shape, so every task written for stills runs on video unchanged.
"""

from dataset.frame_dataset import FrameDataset
from dataset.pair_dataset import PairDataset
from dataset.resolve import MetaStore
from dataset.sequence_dataset import SequenceDataset
from dataset.video_frame_dataset import VideoFrameDataset

__all__ = ["FrameDataset", "PairDataset", "SequenceDataset", "VideoFrameDataset", "MetaStore"]

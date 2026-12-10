"""
The modality declaration, read before any plugin package.

States which modalities exist, at which level they live, how each is loaded and what each needs
before it can be produced. Every other component asks core.modalities.MODALITIES instead of
deciding for itself.

    from core.modalities import MODALITIES
    MODALITIES.level_of("point_cloud")   # "sequence"
"""

from core.modalities import LEVEL_SEQUENCE, MODALITIES
from lib import loaders

MODALITIES.declare(
    "rgb",
    loader=loaders.load_image,
    default_ext=".jpg",
    description="Reference image, everything else is produced against it.",
)

MODALITIES.declare(
    "mask",
    loader=loaders.load_gray,
    default_ext=".png",
    variant_keyed=True,
    requires=("rgb",),
    description="Object mask. Variant is the segmenter, gt for the masks CO3D ships.",
)

MODALITIES.declare(
    "depth",
    loader=loaders.load_array,
    default_ext=".npy",
    variant_keyed=True,
    requires=("rgb",),
    description="Metric depth with the CO3D scale applied. Variant is the estimator.",
)

MODALITIES.declare(
    "point_cloud",
    level=LEVEL_SEQUENCE,
    loader=loaders.load_points,
    default_ext=".ply",
    description="One SfM cloud per capture, the geometry reference for a sequence.",
)

# The example_* plugins stay registered for the framework regression tests, but their
# modalities are deliberately not declared here: a declared modality joins the default
# preprocess list and the data validate counts, and CO3D has no frame tree for them.

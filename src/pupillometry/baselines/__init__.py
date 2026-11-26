"""Independent competitor masks: direct interocular discrepancy, robust LOESS,"""
from .binocular import binocular_disagreement_masks as binocular_disagreement_masks
from .trend import (
    _pad_large_gaps as _pad_large_gaps, _small_islands as _small_islands,
    kret_rejection_mask as kret_rejection_mask, loess_mask as loess_mask,
    robust_loess_trend as robust_loess_trend,
)

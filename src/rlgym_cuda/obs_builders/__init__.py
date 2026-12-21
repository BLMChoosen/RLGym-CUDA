"""Batched GPU observation builders for RLGym-CUDA."""

from .default_obs import CAR_FEAT_DIM, GLOBAL_FEAT_DIM, DefaultObs

__all__ = [
    "CAR_FEAT_DIM",
    "DefaultObs",
    "GLOBAL_FEAT_DIM",
]

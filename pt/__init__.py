"""Transparent pure-PyTorch MoE-EP with autograd (training bprop oracle).

See moe_ep_training/README.md for layout and conventions.
"""

from .config import EpConfig
from .layer import MoEEpTrainingLayer
from .reference import ReferenceMoE

__all__ = ["EpConfig", "MoEEpTrainingLayer", "ReferenceMoE"]

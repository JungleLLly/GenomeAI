"""Multimodal fusion components for GenomeAI V3.

The legacy EncoderOutput-based API is retained alongside the new raw-batch
fusion model so existing package-level imports remain backward compatible.
"""

from genome_models.fusion.config import FusionConfig
from genome_models.fusion.legacy import CrossModalFusion, FusionOutput
from genome_models.fusion.model import MultimodalFusionModel

__all__ = [
    "CrossModalFusion",
    "FusionConfig",
    "FusionOutput",
    "MultimodalFusionModel",
]

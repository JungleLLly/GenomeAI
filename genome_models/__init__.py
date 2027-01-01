"""GenomeAI multimodal encoder and fusion interfaces."""

from genome_models.fusion import CrossModalFusion, FusionOutput
from genome_models.interfaces import (
    DNAEncoderAdapter,
    EncoderOutput,
    Modality,
    MultimodalEncoder,
    ProteinEncoderAdapter,
    RNAEncoderAdapter,
    TextEncoderAdapter,
    masked_mean_pool,
)

__all__ = [
    "CrossModalFusion",
    "DNAEncoderAdapter",
    "EncoderOutput",
    "FusionOutput",
    "Modality",
    "MultimodalEncoder",
    "ProteinEncoderAdapter",
    "RNAEncoderAdapter",
    "TextEncoderAdapter",
    "masked_mean_pool",
]

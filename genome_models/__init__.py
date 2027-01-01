"""GenomeAI multimodal encoder, alignment, and fusion interfaces."""

from genome_models.alignment import (
    EncodedAlignmentBatch,
    EncodedAlignmentPair,
    MultimodalAlignmentEncoder,
)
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
    "EncodedAlignmentBatch",
    "EncodedAlignmentPair",
    "EncoderOutput",
    "FusionOutput",
    "Modality",
    "MultimodalAlignmentEncoder",
    "MultimodalEncoder",
    "ProteinEncoderAdapter",
    "RNAEncoderAdapter",
    "TextEncoderAdapter",
    "masked_mean_pool",
]

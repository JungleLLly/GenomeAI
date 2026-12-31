from __future__ import annotations

from genome_models.dna.model import DNATransformer
from genome_models.rna.config import RNAConfig


class RNATransformer(DNATransformer):
    """Bidirectional k-mer Transformer encoder for RNA transcripts."""

    def __init__(self, config: RNAConfig | None = None):
        super().__init__(config=config or RNAConfig())

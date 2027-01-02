# V3 Phase 3.8.1 — Pairwise Cross-Modal Fusion Smoke Test

## Goal

Exercise the real stop-symbol-filtered fusion dataset through trainable
pairwise cross-modal attention and the existing symmetric InfoNCE objective.
This is a software/optimizer smoke test, not a model-quality benchmark.

## Fusion path

When MultimodalPretrainingConfig.fusion_dim is set, the pipeline:

1. Encodes the source and target sequences with their modality-specific encoders.
2. Applies CrossModalFusion to the two aligned modality streams.
3. Splits the fused token stream back into modality-specific contextualized views.
4. Applies the existing symmetric contrastive loss to those fused views.
5. Optimizes the modality encoders, fusion projections/Transformer, and contrastive
   projection heads together.
6. Saves the fusion state alongside all four encoder states in latest.pt.

The current evidence-backed data contains three pair groups:
DNA-to-RNA, RNA-to-Protein, and RNA-to-Text. Each batch fuses the two modalities
in its pair. All four modalities participate across the three groups; this first
phase does not yet assemble all four modalities into one gene-level sample.

## Real-data smoke command

Run from the repository root in the configured Python environment:

~~~powershell
python -m compileall .\genome_models .\genome_training .\scripts\smoke_test_multimodal_fusion.py .\tests\test_multimodal_pretraining_integration.py .\tests\test_multimodal_pretraining_orchestration.py

python -m unittest discover -s tests -p "test_multimodal_pretraining_integration.py" -v
python -m unittest discover -s tests -p "test_multimodal_pretraining_orchestration.py" -v

python .\scripts\smoke_test_multimodal_fusion.py --data-root "E:\GenomeAIData\06_fusion_training_stopfilter_20270102" --text-tokenizer ".\tokenizer\tokenizer.json" --max-length 128 --pairs-per-group 2 --batch-size 2 --fusion-dim 128 --device auto --precision auto
~~~

The script samples two train and two validation examples from each of the
three pair groups. It writes the sampled alignment file, run configuration,
metrics, checkpoint, and smoke_report.json to a new timestamped directory
under E:\GenomeAIData\08_fusion_smoke_runs.

The original four JSONL files and their split assignments are read-only.
Test examples are not loaded.

## Initialization and interpretation

All four encoder models are randomly initialized in this smoke test. The local
Text tokenizer is loaded from the supplied tokenizer JSON; a missing [PAD]
token is added in memory only. No model checkpoint is loaded or overwritten.

A passing result confirms data loading, tokenization, pair routing, cross-modal
attention, finite contrastive loss, finite gradients, optimizer updates,
validation, and fusion checkpoint serialization. It does not establish
convergence, biological utility, or final model quality.

Duplicate sequence/text content across GeneIDs is accepted as a documented
limitation for this learning experiment. Invalid sequence symbols, missing
records, bad modality references, incompatible tensor dimensions, and
non-finite loss/gradients remain hard failures.

## Hardware notes

The initial settings use 128 tokens per modality, batch size 2, one fusion
Transformer layer, and a 128-dimensional fusion space. These are conservative
smoke-test settings for an 8 GB laptop GPU, not guaranteed memory or throughput
benchmarks. Reduce max-length first if CUDA runs out of memory.

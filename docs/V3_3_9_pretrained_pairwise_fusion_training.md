# V3 Phase 3.9 — Pretrained Pairwise Fusion Training

## Purpose

Train pairwise fusion from the locally audited V1/V2 pretrained encoders. The
launcher has no random-initialization fallback.

## Pretrained assets

Defaults: DNA checkpoints/dna_10000step/best.pt; RNA checkpoints/rna/best.pt;
Protein checkpoints/protein/best.pt; Text checkpoints/best.pt; Text config
configs/biotextgpt.yaml; tokenizer tokenizer/tokenizer.json.

Sequence checkpoints use weights_only=True and strict=True. Text uses the
repository CheckpointManager, strict state loading, and a required tokenizer
SHA-256 match. All parameters are checked for finite values. Native hidden
sizes are DNA 1024, RNA 256, Protein 256, Text 512. The shared Fusion space is
128. DNA/RNA k-mer IDs are checked after T/U normalization. The Text tokenizer
must already contain [PAD]; no token is added.

## Conservative first run

All four pretrained encoders are frozen by default and kept in eval mode,
disabling dropout. Only fusion and contrastive projection parameters train.
Use --unfreeze-encoders to explicitly fine-tune all encoders; this may exceed
8 GB VRAM.

Defaults: max length 256 per modality, batch 2, validation batch 2, gradient
accumulation 8, automatic BF16 selection, one 128-dimensional fusion layer,
10,000 optimizer steps, checkpoint every 250 steps. These are starting
settings, not measured throughput guarantees. Run a short preflight first.

## Dataset

Default root:
E:\GenomeAIData\06_fusion_training_stopfilter_20270102

Must contain dna.jsonl, rna.jsonl, protein.jsonl, text.jsonl and alignment.jsonl.
The orchestration builds one shared AlignmentDatasetIndex for train and
validation. Alignment metadata and each modality JSONL are scanned once per
run; the two datasets reuse the same record byte-offset maps. Test examples
and test records are excluded from the index and are not loaded. Startup emits
byte-based progress every 256 MiB and a per-file completion summary. Record
payloads remain lazy-read from the original files during batch creation.
Source records and split assignments remain read-only. Duplicate-content
leakage remains a documented limitation, not a blocker.

## Live progress and timing logs

The trainer prints and flushes one progress line for every training batch and
every validation batch. Training lines include epoch/batch position, optimizer
step (which advances only at gradient-accumulation boundaries), current batch
loss and pair count, batch compute time, average wall time per processed batch,
epoch elapsed time, estimated remaining epoch time, learning rate, and CUDA
allocated/reserved/peak memory when running on CUDA. Validation lines include
batch position, loss, pair count, batch time, elapsed/average time, and CUDA
memory. The batch compute timer starts after the DataLoader yields the batch;
the epoch elapsed and average wall-batch timers include data loading. ETA is an
online estimate and may fluctuate with variable sequence lengths and I/O.

## Run

PowerShell from repository root:

~~~powershell
$env:PYTHONPATH = "D:\GenomeAI\src;D:\GenomeAI"
python .\scripts\train_pretrained_fusion.py --device cuda --precision bf16
~~~

Short preflight:

~~~powershell
python .\scripts\train_pretrained_fusion.py --device cuda --precision bf16 --max-steps 5 --warmup-steps 1 --save-every-steps 2 --output-dir "E:\GenomeAIData\09_pretrained_fusion_preflight"
~~~

Resume with the same run configuration:

~~~powershell
python .\scripts\train_pretrained_fusion.py --resume "E:\GenomeAIData\09_pretrained_fusion_runs\<run-id>\latest.pt"
~~~

Outputs: run_config.json, pretrained_initialization.json, metrics.jsonl,
latest.pt, best.pt and training_report.json. Mid-epoch checkpoints record the next
unconsumed batch index and resume within the same deterministic sampler epoch.
A changed resolved run configuration is rejected.

## Validation

~~~powershell
python -m compileall .\genome_training .\scripts\train_pretrained_fusion.py .\tests\test_pretrained_fusion_training.py
python -m unittest discover -s tests -p "test_pretrained_fusion_training.py" -v
python -m unittest discover -s tests -p "test_multimodal_pretraining_integration.py" -v
python -m unittest discover -s tests -p "test_multimodal_pretraining_orchestration.py" -v
~~~

The short preflight must complete with finite losses, checkpoint creation and
measured memory before an overnight run.

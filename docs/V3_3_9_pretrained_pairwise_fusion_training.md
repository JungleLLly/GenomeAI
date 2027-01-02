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

Progress output is rate-limited by `--log-every-batches` (default: `100`).
Training and validation each emit one concise summary after every N batches
and at the final batch of the epoch. The summary includes epoch/batch position,
completion percentage, the batch window covered, window-average loss and data
wait/forward/backward/optimizer timings, average wall time per batch, elapsed
time, ETA, learning rate (training), and CUDA allocated/reserved/peak memory.
Timing is still collected for every batch; only console output is sampled.

For detailed diagnosis, set `--log-every-batches 1`. This restores the
per-batch `waiting_for_batch`, `data_ready`, `forward_started`, and
`forward_completed` markers plus a summary for every batch. A value of 1 is
intentionally verbose and should generally be reserved for short debugging
runs. Values greater than 1 do not print intermediate stage markers, keeping
long-running terminal logs compact.

CUDA synchronization is used around measured model/optimizer stages so reported
GPU stage durations include queued kernel execution rather than only CPU launch
time. This adds measurement overhead but makes the timings more useful for
diagnosing slow validation batches. ETA is an online estimate and may fluctuate
with variable sequence lengths and I/O.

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
Changes to the training configuration are rejected; the console log interval may be changed freely when resuming.

## Validation

~~~powershell
python -m compileall .\genome_training .\scripts\train_pretrained_fusion.py .\tests\test_pretrained_fusion_training.py
python -m unittest discover -s tests -p "test_pretrained_fusion_training.py" -v
python -m unittest discover -s tests -p "test_multimodal_pretraining_integration.py" -v
python -m unittest discover -s tests -p "test_multimodal_pretraining_orchestration.py" -v
~~~

The short preflight must complete with finite losses, checkpoint creation and
measured memory before an overnight run.

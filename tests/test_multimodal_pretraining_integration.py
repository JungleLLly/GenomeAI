from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from torch import nn

from genome_data import BioTextRecord, EntityReference, Modality, SequenceMetadata, SequenceRecord
from genome_models.interfaces import (
    DNAEncoderAdapter,
    ProteinEncoderAdapter,
    RNAEncoderAdapter,
    TextEncoderAdapter,
)
from genome_training.pretraining import (
    MultimodalPretrainingConfig,
    run_multimodal_pretraining,
)

_MODALITIES = ("dna", "rna", "protein", "text")
_PAIRINGS = (("dna", "rna"), ("rna", "protein"), ("protein", "text"), ("text", "dna"))


class TinyTokenizer:
    PAD_ID = 0

    def encode(self, value: str) -> list[int]:
        return [ord(char) % 15 + 1 for char in value]


class TinySequenceModel(nn.Module):
    def __init__(self, hidden_size: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(32, hidden_size)
        self.encode_calls = 0

    def encode(self, input_ids: torch.Tensor, attention_mask=None) -> torch.Tensor:
        self.encode_calls += 1
        return self.embedding(input_ids)


class TinyTextModel(TinySequenceModel):
    pass


def make_record(modality: str, record_id: str, split: str, value: str) -> dict:
    if modality == "text":
        return BioTextRecord(
            record_id=record_id, text=value, title=f"Fixture {record_id}", split=split
        ).__dict__
    return SequenceRecord(
        record_id=record_id,
        modality=Modality(modality),
        entity=EntityReference(entity_type="fixture_gene", entity_id=record_id),
        sequence=value,
        sequence_metadata=SequenceMetadata(length=len(value)),
        split=split,
    ).to_dict()


def write_synthetic_corpus(root: Path) -> tuple[Path, dict[str, str]]:
    record_rows = {modality: [] for modality in _MODALITIES}
    alignment_rows = []
    for split in ("train", "validation", "test"):
        examples_per_pair = 2 if split != "test" else 1
        for pair_index, (source_modality, target_modality) in enumerate(_PAIRINGS):
            for item_index in range(examples_per_pair):
                example_id = f"{split}-{pair_index}-{item_index}"
                source_id = f"{example_id}-{source_modality}"
                target_id = f"{example_id}-{target_modality}"
                fixture_sequences = {
                    "dna": "ACGT" + ("A" * item_index) + "TGCA",
                    "rna": "ACGU" + ("A" * item_index) + "UGCA",
                    "protein": "ACDE" + ("F" * item_index) + "GHIK",
                }
                source_value = (
                    f"synthetic {source_modality} fixture {item_index}"
                    if source_modality == "text"
                    else fixture_sequences[source_modality]
                )
                target_value = (
                    f"synthetic {target_modality} fixture {item_index}"
                    if target_modality == "text"
                    else fixture_sequences[target_modality]
                )
                record_rows[source_modality].append(make_record(
                    source_modality, source_id, split, source_value,
                ))
                record_rows[target_modality].append(make_record(
                    target_modality, target_id, split, target_value,
                ))
                alignment_rows.append({
                    "example_id": example_id,
                    "split": split,
                    "pair": {
                        "source_modality": source_modality,
                        "target_modality": target_modality,
                        "source_record_id": source_id,
                        "target_record_id": target_id,
                        "relation_id": f"relation-{pair_index}",
                        "relation_type": "synthetic_fixture",
                        "evidence": [{"source": "unit-test", "evidence_id": example_id}],
                        "qualifiers": {"fixture": True},
                    },
                })

    record_paths = {}
    for modality, rows in record_rows.items():
        path = root / f"{modality}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        record_paths[modality] = str(path)
    alignment_path = root / "alignment.jsonl"
    alignment_path.write_text(
        "".join(json.dumps(row) + "\n" for row in alignment_rows), encoding="utf-8"
    )
    return alignment_path, record_paths


def make_encoders():
    models = {modality: TinySequenceModel() for modality in _MODALITIES}
    adapters = {
        "dna": DNAEncoderAdapter(models["dna"], pad_token_id=0),
        "rna": RNAEncoderAdapter(models["rna"], pad_token_id=0),
        "protein": ProteinEncoderAdapter(models["protein"], pad_token_id=0),
        "text": TextEncoderAdapter(models["text"], pad_token_id=0),
    }
    return adapters, models


def make_config(alignment_path, record_paths, output_dir, *, epochs=1, log_every_batches=100):
    return MultimodalPretrainingConfig(
        alignment_jsonl=str(alignment_path),
        record_paths=record_paths,
        max_lengths={modality: 16 for modality in _MODALITIES},
        input_dims={modality: 4 for modality in _MODALITIES},
        output_dir=str(output_dir),
        train_batch_size=2,
        validation_batch_size=2,
        grad_accumulation_steps=4,
        num_workers=0,
        pin_memory=False,
        projection_dim=4,
        fusion_dim=8,
        fusion_num_layers=1,
        fusion_num_heads=2,
        fusion_dropout=0.0,
        learning_rate=1e-3,
        scheduler="constant",
        precision="fp32",
        device="cpu",
        seed=17,
        epochs=epochs,
        log_every_batches=log_every_batches,
    )


class MultimodalPretrainingIntegrationTests(unittest.TestCase):
    def test_closes_lazy_record_handles_when_training_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alignment_path, record_paths = write_synthetic_corpus(root)
            dna_path = Path(record_paths["dna"])
            rows = [json.loads(line) for line in dna_path.read_text(encoding="utf-8").splitlines()]
            rows[0]["sequence"] = "ACGT-ACGT"
            rows[0]["sequence_metadata"]["length"] = len(rows[0]["sequence"])
            dna_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            tokenizers = {modality: TinyTokenizer() for modality in _MODALITIES}
            encoders, _ = make_encoders()
            with self.assertRaisesRegex(ValueError, "invalid dna symbols"):
                run_multimodal_pretraining(
                    make_config(alignment_path, record_paths, root / "failed_run"),
                    encoders=encoders,
                    tokenizers=tokenizers,
                )
            # On Windows this unlink fails if the failed run leaked its lazy file handle.
            dna_path.unlink()

    def test_four_modality_train_validation_checkpoint_and_resume(self):
        torch.manual_seed(123)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alignment_path, record_paths = write_synthetic_corpus(root)
            output_dir = root / "run"
            tokenizers = {modality: TinyTokenizer() for modality in _MODALITIES}
            encoders, models = make_encoders()
            first = None
            resumed = None
            try:
                progress_log = io.StringIO()
                with redirect_stdout(progress_log):
                    first = run_multimodal_pretraining(
                        make_config(alignment_path, record_paths, output_dir),
                        encoders=encoders,
                        tokenizers=tokenizers,
                    )
                progress_text = progress_log.getvalue()
                self.assertIn("[train] epoch=1/1 batch=4/4 progress=100.0%", progress_text)
                self.assertIn("[validation] batch=4/4 progress=100.0%", progress_text)
                self.assertNotIn("waiting_for_batch", progress_text)
                self.assertNotIn("forward_started", progress_text)
                self.assertNotIn("batch=5/4", progress_text)

                self.assertEqual(first.train_dataset.split, "train")
                self.assertEqual(first.validation_dataset.split, "validation")
                self.assertIs(first.train_dataset.index, first.validation_dataset.index)
                self.assertEqual(
                    first.train_dataset.index.scan_counts,
                    {"alignment": 1, "dna": 1, "rna": 1, "protein": 1, "text": 1},
                )
                self.assertNotIn("test", first.train_dataset.index.samples_by_split)
                self.assertEqual(len(first.train_dataset), 8)
                self.assertEqual(len(first.validation_dataset), 8)
                train_ids = {row["example_id"] for row in first.train_dataset.samples}
                validation_ids = {row["example_id"] for row in first.validation_dataset.samples}
                self.assertTrue(all(example_id.startswith("train-") for example_id in train_ids))
                self.assertTrue(all(example_id.startswith("validation-") for example_id in validation_ids))
                self.assertFalse(any(example_id.startswith("test-") for example_id in train_ids))
                self.assertFalse(any(example_id.startswith("test-") for example_id in validation_ids))

                # The public dataset split attribute and the IDs selected from
                # the alignment manifest are the authoritative split checks.
                # Dataset records are lazy-loaded and may hold open file handles.
                self.assertEqual(len(first.history), 1)
                self.assertEqual(first.trainer.global_step, 1)
                self.assertGreater(first.history[0]["train"]["pairs"], 0)
                self.assertIn("validation", first.history[0])
                for modality, model in models.items():
                    self.assertGreater(model.encode_calls, 0, f"{modality} encoder was not exercised.")

                self.assertTrue((output_dir / "run_config.json").is_file())
                self.assertTrue((output_dir / "metrics.jsonl").is_file())
                checkpoint = output_dir / "latest.pt"
                self.assertTrue(checkpoint.is_file())
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                self.assertEqual(set(saved["encoder_states"]), set(_MODALITIES))
                self.assertIsNotNone(saved["fusion_state"])
                self.assertEqual(saved["next_epoch"], 1)

                resumed_encoders, _ = make_encoders()
                with redirect_stdout(io.StringIO()):
                    resumed = run_multimodal_pretraining(
                        make_config(
                            alignment_path, record_paths, output_dir,
                            epochs=2, log_every_batches=1,
                        ),
                        encoders=resumed_encoders,
                        tokenizers=tokenizers,
                        resume_from=checkpoint,
                    )
                self.assertEqual(len(resumed.history), 1)
                self.assertEqual(resumed.history[0]["epoch"], 2)
                self.assertEqual(resumed.trainer.global_step, 2)
                self.assertEqual(resumed.trainer.start_epoch, 1)

                with (output_dir / "metrics.jsonl").open(encoding="utf-8") as handle:
                    metrics = [json.loads(line) for line in handle if line.strip()]
                self.assertEqual([row["epoch"] for row in metrics], [1, 2])
            finally:
                # On Windows, TemporaryDirectory cannot remove JSONL files
                # while lazy datasets still own open handles.
                if first is not None:
                    first.train_dataset.close()
                    first.validation_dataset.close()
                if resumed is not None:
                    resumed.train_dataset.close()
                    resumed.validation_dataset.close()


    def test_log_interval_one_keeps_detailed_batch_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alignment_path, record_paths = write_synthetic_corpus(root)
            tokenizers = {modality: TinyTokenizer() for modality in _MODALITIES}
            encoders, _ = make_encoders()
            run = None
            try:
                output = io.StringIO()
                with redirect_stdout(output):
                    run = run_multimodal_pretraining(
                        make_config(
                            alignment_path, record_paths, root / "verbose_run",
                            log_every_batches=1,
                        ),
                        encoders=encoders,
                        tokenizers=tokenizers,
                    )
                logged = output.getvalue()
                self.assertIn("[train] epoch=1/1 batch=1/4 waiting_for_batch", logged)
                self.assertIn("[train] epoch=1/1 batch=1/4 forward_started", logged)
                self.assertIn("[validation] batch=1/4 waiting_for_batch", logged)
                self.assertIn("[validation] batch=4/4 forward_completed", logged)
            finally:
                if run is not None:
                    run.train_dataset.close()
                    run.validation_dataset.close()



if __name__ == "__main__":
    unittest.main()

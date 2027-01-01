from __future__ import annotations

import unittest

import torch

from genome_training.alignment_evaluation import (
    AlignmentEvaluationConfig,
    AlignmentRetrievalEvaluator,
)
from tests.test_multimodal_alignment_training import batch, make_trainer


def test_batch(ids, *, split="test", prefix="x"):
    item = batch(len(ids))["groups"]["dna_to_protein"]
    item["source_input_ids"] = torch.tensor(ids, dtype=torch.long)
    item["target_input_ids"] = torch.tensor(ids, dtype=torch.long)
    item["source_attention_mask"] = torch.ones_like(item["source_input_ids"], dtype=torch.bool)
    item["target_attention_mask"] = torch.ones_like(item["target_input_ids"], dtype=torch.bool)
    item["metadata"] = tuple({
        "example_id": f"{prefix}-{i}",
        "source_record_id": f"dna-{prefix}-{i}",
        "target_record_id": f"protein-{prefix}-{i}",
        "relation_id": "rel-1",
        "relation_type": "encodes",
        "evidence": [{"source": "unit-test", "reference": f"ref-{i}"}],
        "qualifiers": {},
        "split": split,
    } for i in range(len(ids)))
    return {"groups": {"dna_to_protein": item}}


class AlignmentEvaluationTests(unittest.TestCase):
    def test_full_split_candidates_span_multiple_batches(self):
        trainer, _ = make_trainer()
        evaluator = AlignmentRetrievalEvaluator(trainer)
        result = evaluator.evaluate([
            test_batch([[1, 2], [3, 4]], prefix="a"),
            test_batch([[5, 6], [7, 8]], prefix="b"),
        ])
        group = result["groups"]["dna_to_protein"]
        self.assertEqual(group["candidate_count"], 4)
        self.assertEqual(group["query_count"], 8)
        self.assertIn("10", group["recall"])
        self.assertEqual(result["overall"]["pairs"], 4)

    def test_rejects_non_test_split(self):
        trainer, _ = make_trainer()
        evaluator = AlignmentRetrievalEvaluator(trainer)
        with self.assertRaisesRegex(ValueError, "expected split"):
            evaluator.evaluate([test_batch([[1, 2], [3, 4]], split="validation")])

    def test_rejects_missing_evidence(self):
        trainer, _ = make_trainer()
        raw = test_batch([[1, 2], [3, 4]])
        raw["groups"]["dna_to_protein"]["metadata"][0]["evidence"] = []
        with self.assertRaisesRegex(ValueError, "no evidence"):
            AlignmentRetrievalEvaluator(trainer).evaluate([raw])

    def test_rejects_duplicate_target_records(self):
        trainer, _ = make_trainer()
        raw = test_batch([[1, 2], [3, 4]])
        metadata = list(raw["groups"]["dna_to_protein"]["metadata"])
        metadata[1]["target_record_id"] = metadata[0]["target_record_id"]
        raw["groups"]["dna_to_protein"]["metadata"] = tuple(metadata)
        with self.assertRaisesRegex(ValueError, "duplicate target_record_id"):
            AlignmentRetrievalEvaluator(trainer).evaluate([raw])

    def test_ties_are_ranked_deterministically(self):
        scores = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        ranks = AlignmentRetrievalEvaluator._rank_rows(scores)
        self.assertEqual(ranks.tolist(), [1, 2])

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            AlignmentEvaluationConfig(ks=(5, 1))
        with self.assertRaises(ValueError):
            AlignmentEvaluationConfig(max_candidates_per_group=1)


if __name__ == "__main__":
    unittest.main()

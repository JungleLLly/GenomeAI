from __future__ import annotations

import unittest

from genome_data.alignment_dataset import ModalityPairBatchSampler, create_alignment_dataloader


class FakeDataset:
    def __init__(self, samples):
        self.samples = samples



class FakeLoadableDataset(FakeDataset):
    pad_token_ids = {"dna": 0, "protein": 0}

    def __getitem__(self, index):
        item = self.samples[index]
        return {
            "source_modality": item["source_modality"],
            "target_modality": item["target_modality"],
            "source_input_ids": __import__("torch").tensor([index + 1, index + 2]),
            "target_input_ids": __import__("torch").tensor([index + 2, index + 3]),
            "example_id": str(index),
            "source_record_id": "source-" + str(index),
            "target_record_id": "target-" + str(index),
            "relation_id": "relation-" + str(index),
            "relation_type": "fixture",
            "evidence": [{"source": "fixture"}],
            "qualifiers": {},
            "split": "train",
        }


def sample(source, target):
    return {"source_modality": source, "target_modality": target}


class ModalityPairBatchSamplerTests(unittest.TestCase):
    def test_batches_are_homogeneous_and_keep_every_pair(self):
        dataset = FakeDataset(
            [sample("dna", "protein") for _ in range(5)]
            + [sample("text", "dna") for _ in range(4)]
        )
        sampler = ModalityPairBatchSampler(
            dataset, batch_size=2, shuffle=False
        )
        batches = list(sampler)
        self.assertEqual(len(batches), 4)
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(9)))
        for batch in batches:
            self.assertGreaterEqual(len(batch), 2)
            keys = {
                dataset.samples[index]["source_modality"] + "_to_"
                + dataset.samples[index]["target_modality"]
                for index in batch
            }
            self.assertEqual(len(keys), 1)

    def test_singleton_tail_is_merged_not_dropped(self):
        dataset = FakeDataset([sample("dna", "rna") for _ in range(5)])
        sampler = ModalityPairBatchSampler(dataset, batch_size=2, shuffle=False)
        batches = list(sampler)
        self.assertEqual([len(batch) for batch in batches], [2, 3])
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(5)))

    def test_singleton_group_requires_explicit_drop(self):
        dataset = FakeDataset(
            [sample("dna", "protein") for _ in range(2)]
            + [sample("text", "rna")]
        )
        with self.assertRaisesRegex(ValueError, "Singleton modality groups"):
            ModalityPairBatchSampler(dataset, batch_size=2)
        sampler = ModalityPairBatchSampler(
            dataset, batch_size=2, singleton_policy="drop", shuffle=False
        )
        self.assertEqual(list(sampler), [[0, 1]])
        self.assertEqual(sampler.singleton_groups["text_to_rna"], (2,))

    def test_all_singletons_are_rejected_even_with_drop(self):
        dataset = FakeDataset([
            sample("dna", "protein"), sample("text", "rna")
        ])
        with self.assertRaisesRegex(ValueError, "No modality-pair group"):
            ModalityPairBatchSampler(
                dataset, batch_size=2, singleton_policy="drop"
            )

    def test_seed_and_epoch_control_order(self):
        dataset = FakeDataset([sample("dna", "protein") for _ in range(12)])
        first = ModalityPairBatchSampler(dataset, batch_size=3, seed=17)
        second = ModalityPairBatchSampler(dataset, batch_size=3, seed=17)
        self.assertEqual(list(first), list(second))
        first.set_epoch(1)
        second.set_epoch(1)
        self.assertEqual(list(first), list(second))
        self.assertNotEqual(list(first), list(ModalityPairBatchSampler(
            dataset, batch_size=3, seed=17
        )))


    def test_pair_aware_dataloader_uses_homogeneous_batches(self):
        dataset = FakeLoadableDataset(
            [sample("dna", "protein") for _ in range(5)]
            + [sample("text", "dna") for _ in range(4)]
        )
        loader = create_alignment_dataloader(
            dataset, batch_size=2, shuffle=False,
            group_by_modality_pair=True,
        )
        self.assertEqual(len(loader), 4)
        for batch in loader:
            self.assertEqual(len(batch["groups"]), 1)
            group = next(iter(batch["groups"].values()))
            self.assertGreaterEqual(group["source_input_ids"].shape[0], 2)

    def test_rejects_batch_size_below_two(self):
        with self.assertRaisesRegex(ValueError, "at least 2"):
            ModalityPairBatchSampler(
                FakeDataset([sample("dna", "protein")]), batch_size=1
            )


if __name__ == "__main__":
    unittest.main()

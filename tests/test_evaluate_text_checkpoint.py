import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_text_checkpoint import iter_non_overlapping_blocks


class NonOverlappingBlockTests(unittest.TestCase):
    def test_scores_each_next_token_target_exactly_once(self):
        tokens = torch.arange(11, dtype=torch.long)
        blocks = list(iter_non_overlapping_blocks(tokens, block_size=4))

        x = torch.cat([item[0] for item in blocks])
        y = torch.cat([item[1] for item in blocks])

        self.assertEqual(x.tolist(), list(range(10)))
        self.assertEqual(y.tolist(), list(range(1, 11)))
        self.assertEqual([len(item[0]) for item in blocks], [4, 4, 2])

    def test_short_sequence_uses_one_partial_block(self):
        tokens = torch.tensor([10, 11, 12], dtype=torch.long)
        blocks = list(iter_non_overlapping_blocks(tokens, block_size=8))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0][0].tolist(), [10, 11])
        self.assertEqual(blocks[0][1].tolist(), [11, 12])

    def test_single_token_has_no_targets(self):
        tokens = torch.tensor([10], dtype=torch.long)
        self.assertEqual(list(iter_non_overlapping_blocks(tokens, block_size=8)), [])

    def test_rejects_invalid_tensor(self):
        with self.assertRaises(ValueError):
            list(iter_non_overlapping_blocks(torch.ones((2, 2), dtype=torch.long), 4))
        with self.assertRaises(ValueError):
            list(iter_non_overlapping_blocks(torch.arange(4), 0))


if __name__ == "__main__":
    unittest.main()

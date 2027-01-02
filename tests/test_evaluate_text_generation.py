import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.evaluate_text_generation import (
    analyze_generated_tokens,
    generate_sample,
    prepare_prompt_ids,
)


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def encode(self, text):
        return FakeEncoding([ord(char) % 20 for char in text])

    def decode(self, ids, skip_special_tokens=True):
        return ",".join(str(token_id) for token_id in ids)


class FakeModel(torch.nn.Module):
    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return torch.cat(
            [input_ids, torch.tensor([[7, 7, 8, 9]], device=input_ids.device)],
            dim=1,
        )


class GenerationDiagnosticsTests(unittest.TestCase):
    def test_prompt_is_truncated_to_context_window(self):
        ids = prepare_prompt_ids(
            FakeTokenizer(),
            "abcdefgh",
            max_seq_len=3,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(ids.shape), (1, 3))
        self.assertEqual(ids.tolist()[0], [ord(c) % 20 for c in "fgh"])

    def test_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            prepare_prompt_ids(
                FakeTokenizer(), "  ", max_seq_len=8, device=torch.device("cpu")
            )

    def test_repetition_and_special_token_metrics(self):
        metrics = analyze_generated_tokens([4, 4, 4, 5], {5})
        self.assertEqual(metrics["generated_tokens"], 4)
        self.assertEqual(metrics["unique_tokens"], 2)
        self.assertAlmostEqual(metrics["unique_token_ratio"], 0.5)
        self.assertAlmostEqual(metrics["repeated_token_ratio"], 0.5)
        self.assertEqual(metrics["special_token_count"], 1)
        self.assertAlmostEqual(metrics["special_token_ratio"], 0.25)
        self.assertAlmostEqual(metrics["repeated_bigram_ratio"], 1.0 / 3.0)

    def test_empty_generation_metrics_are_finite(self):
        metrics = analyze_generated_tokens([])
        self.assertEqual(metrics["generated_tokens"], 0)
        self.assertEqual(metrics["unique_token_ratio"], 0.0)
        self.assertEqual(metrics["repeated_bigram_ratio"], 0.0)
        self.assertTrue(metrics["empty_generation"])

    def test_generate_sample_records_only_new_tokens(self):
        model = FakeModel()
        sample = generate_sample(
            model,
            FakeTokenizer(),
            "abc",
            max_seq_len=8,
            max_new_tokens=4,
            temperature=0.8,
            top_k=5,
            seed=42,
            device=torch.device("cpu"),
            use_bf16=False,
            special_token_ids={8},
        )
        self.assertEqual(sample["generated_token_ids"], [7, 7, 8, 9])
        self.assertEqual(sample["diagnostics"]["special_token_count"], 1)
        self.assertEqual(model.kwargs["max_new_tokens"], 4)
        self.assertEqual(model.kwargs["temperature"], 0.8)
        self.assertEqual(model.kwargs["top_k"], 5)

    def test_rejects_invalid_generation_settings(self):
        with self.assertRaises(ValueError):
            generate_sample(
                FakeModel(), FakeTokenizer(), "abc",
                max_seq_len=8, max_new_tokens=0, temperature=0.8,
                top_k=5, seed=42, device=torch.device("cpu"), use_bf16=False,
            )


if __name__ == "__main__":
    unittest.main()

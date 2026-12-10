import unittest

import torch

from llm_project.heldout_eval import evaluate_token_stream
from llm_project.model import DecoderOnlyTransformer


class HeldoutEvaluationTests(unittest.TestCase):
    def test_evaluates_every_next_token_and_restores_model_mode(self) -> None:
        torch.manual_seed(7)
        model = DecoderOnlyTransformer(
            vocab_size=11,
            d_model=8,
            n_heads=2,
            n_layers=1,
            context_length=4,
        )
        model.train()
        token_ids = torch.arange(10, dtype=torch.long) % 11

        result = evaluate_token_stream(
            model,
            token_ids,
            pad_id=0,
            batch_size=2,
        )

        self.assertEqual(result["tokens_evaluated"], token_ids.numel() - 1)
        self.assertTrue(torch.isfinite(torch.tensor(result["cross_entropy"])))
        self.assertTrue(torch.isfinite(torch.tensor(result["perplexity"])))
        self.assertTrue(model.training)

    def test_rejects_too_short_or_invalid_token_streams(self) -> None:
        model = DecoderOnlyTransformer(
            vocab_size=8,
            d_model=8,
            n_heads=2,
            n_layers=1,
            context_length=4,
        )

        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            evaluate_token_stream(
                model,
                torch.tensor([1]),
                pad_id=0,
            )
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            evaluate_token_stream(
                model,
                torch.tensor([[1, 2]]),
                pad_id=0,
            )


if __name__ == "__main__":
    unittest.main()

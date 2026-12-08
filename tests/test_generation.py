import unittest
from unittest.mock import patch

import torch

from llm_project.generation import generate_tokens
from llm_project.model import DecoderOnlyTransformer


class GenerationTests(unittest.TestCase):
    def test_sampling_is_seeded_and_restores_model_mode(self) -> None:
        torch.manual_seed(7)
        model = DecoderOnlyTransformer(
            vocab_size=16,
            d_model=8,
            n_heads=2,
            n_layers=1,
            context_length=4,
        )
        model.train()

        first = generate_tokens(
            model,
            [1, 2],
            max_new_tokens=8,
            top_k=4,
            seed=19,
        )
        second = generate_tokens(
            model,
            [1, 2],
            max_new_tokens=8,
            top_k=4,
            seed=19,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertTrue(model.training)

    def test_generation_stops_at_eos_and_rejects_bad_inputs(self) -> None:
        model = DecoderOnlyTransformer(
            vocab_size=8,
            d_model=8,
            n_heads=2,
            n_layers=1,
            context_length=4,
        )

        def eos_logits(input_ids: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros(input_ids.size(0), input_ids.size(1), 8)
            logits[..., 0] = 10.0
            return logits

        with patch.object(model, "forward", side_effect=eos_logits):
            result = generate_tokens(
                model,
                [1],
                max_new_tokens=5,
                eos_id=0,
                seed=2,
            )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[-1], 0)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            generate_tokens(model, [])


if __name__ == "__main__":
    unittest.main()

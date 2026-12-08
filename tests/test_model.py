import unittest

import torch
from torch.nn import functional as F

from llm_project.model import DecoderOnlyTransformer


class DecoderOnlyTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(13)
        self.model = DecoderOnlyTransformer(
            vocab_size=31,
            d_model=16,
            n_heads=4,
            n_layers=2,
            context_length=8,
            dropout=0.0,
        )

    def test_forward_returns_logits_for_each_position(self) -> None:
        input_ids = torch.randint(0, 31, (2, 6))

        logits = self.model(input_ids)

        self.assertEqual(tuple(logits.shape), (2, 6, 31))

    def test_causal_mask_blocks_future_tokens(self) -> None:
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4, 5, 6]])
        changed_future = torch.tensor([[1, 2, 3, 20, 21, 22]])

        with torch.no_grad():
            first_logits = self.model(first)
            changed_logits = self.model(changed_future)

        torch.testing.assert_close(first_logits[:, :3], changed_logits[:, :3])

    def test_next_token_loss_propagates_finite_gradients(self) -> None:
        input_ids = torch.randint(0, 31, (3, 7))
        logits = self.model(input_ids[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, self.model.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )

        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        attention_gradient = self.model.blocks[0].attention.attention.in_proj_weight.grad
        self.assertIsNotNone(attention_gradient)
        self.assertTrue(torch.isfinite(attention_gradient).all().item())
        self.assertGreater(attention_gradient.abs().sum().item(), 0.0)

    def test_initial_next_token_loss_is_in_a_stable_range(self) -> None:
        input_ids = torch.randint(0, 31, (3, 7))
        logits = self.model(input_ids[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, self.model.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertLess(loss.item(), 10.0)

    def test_tied_embeddings_share_parameters(self) -> None:
        self.assertIs(self.model.lm_head.weight, self.model.token_embedding.weight)

    def test_forward_rejects_sequences_past_context_length(self) -> None:
        input_ids = torch.randint(0, 31, (2, 9))

        with self.assertRaisesRegex(ValueError, "exceeds the configured context"):
            self.model(input_ids)

    def test_invalid_attention_dimensions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible by n_heads"):
            DecoderOnlyTransformer(
                vocab_size=31,
                d_model=15,
                n_heads=4,
                n_layers=2,
                context_length=8,
            )


if __name__ == "__main__":
    unittest.main()

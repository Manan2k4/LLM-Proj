import unittest

import torch

from llm_project.milestone2 import NextTokenMLP, next_token_loss, train_step


class NextTokenMLPTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = NextTokenMLP(vocab_size=17, embedding_dim=8, hidden_dim=16)

    def test_forward_returns_logits_for_each_input_token(self) -> None:
        token_ids = torch.randint(0, 17, (2, 5))

        logits = self.model(token_ids)

        self.assertEqual(tuple(logits.shape), (2, 5, 17))

    def test_next_token_loss_is_finite_scalar(self) -> None:
        token_ids = torch.randint(0, 17, (3, 6))

        loss = next_token_loss(self.model, token_ids)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_train_step_updates_parameters(self) -> None:
        token_ids = torch.randint(0, 17, (4, 6))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        before = [parameter.detach().clone() for parameter in self.model.parameters()]

        loss = train_step(self.model, optimizer, token_ids)

        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(before, self.model.parameters())
            )
        )

    def test_loss_rejects_sequences_without_a_target(self) -> None:
        token_ids = torch.randint(0, 17, (2, 1))

        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            next_token_loss(self.model, token_ids)


if __name__ == "__main__":
    unittest.main()

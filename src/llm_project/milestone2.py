"""A minimal next-token MLP for validating the training fundamentals."""

import torch
from torch import nn
from torch.nn import functional as F


class NextTokenMLP(nn.Module):
    """Predict each next token from only the current token embedding."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("embedding_dim and hidden_dim must be positive")

        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence)")
        return self.predictor(self.embedding(token_ids))


def next_token_loss(model: NextTokenMLP, token_ids: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy for predicting each token's immediate successor."""
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape (batch, sequence)")
    if token_ids.size(1) < 2:
        raise ValueError("token sequences must contain at least two tokens")

    inputs = token_ids[:, :-1]
    targets = token_ids[:, 1:]
    logits = model(inputs)
    return F.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
    )


def train_step(
    model: NextTokenMLP,
    optimizer: torch.optim.Optimizer,
    token_ids: torch.Tensor,
) -> float:
    """Perform one optimizer update and return the pre-update loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = next_token_loss(model, token_ids)
    loss.backward()
    optimizer.step()
    return float(loss.detach().item())

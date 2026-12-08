"""Autoregressive sampling from a trained decoder-only model."""

import math
from typing import Sequence

import torch

from llm_project.model import DecoderOnlyTransformer


def generate_tokens(
    model: DecoderOnlyTransformer,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 40,
    eos_id: int | None = None,
    seed: int = 42,
) -> list[int]:
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive when provided")
    if any(token_id < 0 or token_id >= model.vocab_size for token_id in prompt_ids):
        raise ValueError("prompt contains a token outside the model vocabulary")
    if eos_id is not None and not 0 <= eos_id < model.vocab_size:
        raise ValueError("eos_id is outside the model vocabulary")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    generated = list(prompt_ids)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = generated[-model.context_length :]
                input_ids = torch.tensor(
                    [context],
                    dtype=torch.long,
                    device=device,
                )
                logits = model(input_ids)[0, -1] / temperature
                if top_k is not None:
                    count = min(top_k, logits.numel())
                    cutoff = torch.topk(logits, count).values[-1]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                next_token = int(
                    torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    ).item()
                )
                generated.append(next_token)
                if eos_id is not None and next_token == eos_id:
                    break
    finally:
        model.train(was_training)
    return generated

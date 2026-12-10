"""Evaluate a trained checkpoint on a wholly unseen text source."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from llm_project.experiment import write_json_atomic
from llm_project.model import DecoderOnlyTransformer
from llm_project.token_cache import load_token_cache
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import CHECKPOINT_FORMAT_VERSION, Trainer, sha256_file


@torch.no_grad()
def evaluate_token_stream(
    model: DecoderOnlyTransformer,
    token_ids: torch.Tensor,
    *,
    pad_id: int,
    batch_size: int = 8,
) -> dict[str, int | float]:
    if token_ids.dtype != torch.long or token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional torch.long tensor")
    if token_ids.numel() < 2:
        raise ValueError("held-out token stream must contain at least two tokens")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0 <= pad_id < model.vocab_size:
        raise ValueError("pad_id is outside the model vocabulary")
    if token_ids.min().item() < 0 or token_ids.max().item() >= model.vocab_size:
        raise ValueError("held-out token IDs are outside the model vocabulary")

    context_length = model.context_length
    windows = [
        token_ids[start : start + context_length + 1]
        for start in range(0, token_ids.numel() - 1, context_length)
    ]
    device = next(model.parameters()).device
    previous_mode = model.training
    model.eval()
    summed_loss = 0.0
    token_count = 0
    try:
        for start in range(0, len(windows), batch_size):
            batch_windows = windows[start : start + batch_size]
            input_length = max(window.numel() - 1 for window in batch_windows)
            input_batch = torch.full(
                (len(batch_windows), input_length),
                pad_id,
                dtype=torch.long,
                device=device,
            )
            target_batch = torch.full(
                (len(batch_windows), input_length),
                -100,
                dtype=torch.long,
                device=device,
            )
            for row, window in enumerate(batch_windows):
                input_ids = window[:-1]
                targets = window[1:]
                input_batch[row, : input_ids.numel()] = input_ids.to(device)
                target_batch[row, : targets.numel()] = targets.to(device)

            logits = model(input_batch)
            batch_loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                target_batch.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            summed_loss += float(batch_loss.item())
            token_count += int((target_batch != -100).sum().item())
    finally:
        model.train(previous_mode)

    mean_loss = summed_loss / token_count
    return {
        "tokens_evaluated": token_count,
        "cross_entropy": mean_loss,
        "perplexity": math.exp(mean_loss),
    }


def evaluate_unseen_source(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    summary = json.loads(
        (run_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    dataset_dir = Path(args.dataset_dir)
    metadata = json.loads(
        (dataset_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if "holdout" not in metadata:
        raise ValueError("prepared corpus does not declare a held-out source")
    heldout_sources = [
        source
        for source in metadata.get("sources", [])
        if source.get("role") == "holdout"
    ]
    if not heldout_sources:
        raise ValueError("prepared corpus metadata has no held-out sources")

    tokenizer_path = Path(args.tokenizer)
    tokenizer = BytePairTokenizer.load(tokenizer_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    if tokenizer_hash != summary["tokenizer_sha256"]:
        raise ValueError("evaluation tokenizer does not match the trained model")

    holdout = metadata["holdout"]
    holdout_text_path = dataset_dir / holdout["filename"]
    token_ids = load_token_cache(
        Path(args.cache_dir) / "holdout_tokens.pt",
        holdout_text_path,
        tokenizer_path,
        "holdout",
    )
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else run_dir / summary["checkpoint"]
    )
    checkpoint = Trainer._read_checkpoint(checkpoint_path)
    if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("checkpoint format version is not supported")
    if checkpoint["tokenizer_fingerprint"] != tokenizer_hash:
        raise ValueError("checkpoint tokenizer fingerprint does not match")
    if checkpoint["training_config"] != summary["training"]:
        raise ValueError("checkpoint training configuration differs from run summary")

    model_dimensions = summary["model"]
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation was requested but CUDA is unavailable")

    torch.manual_seed(summary["training"]["seed"])
    initial_model = DecoderOnlyTransformer(**model_dimensions).to(device)
    initial_metrics = evaluate_token_stream(
        initial_model,
        token_ids,
        pad_id=tokenizer.pad_id,
        batch_size=args.batch_size,
    )
    model = DecoderOnlyTransformer(**model_dimensions).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    trained_metrics = evaluate_token_stream(
        model,
        token_ids,
        pad_id=tokenizer.pad_id,
        batch_size=args.batch_size,
    )

    result = {
        "format": "llm-project-heldout-evaluation",
        "format_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "step": checkpoint["global_step"],
        "tokenizer_sha256": tokenizer_hash,
        "training_dataset_fingerprint": checkpoint["dataset_fingerprint"],
        "heldout_sources": heldout_sources,
        "heldout_text_sha256": holdout["sha256"],
        "initialization": initial_metrics,
        "trained_checkpoint": trained_metrics,
        "batch_size": args.batch_size,
        "device": str(device),
        "split_policy": "entire source excluded from training and tokenizer fitting",
    }
    write_json_atomic(run_dir / "heldout_evaluation.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    print(json.dumps(evaluate_unseen_source(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Train, evaluate, and sample from a local corpus experiment."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from llm_project.generation import generate_tokens
from llm_project.model import DecoderOnlyTransformer
from llm_project.token_cache import load_token_cache
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import Trainer, TrainingConfig, sha256_file


EXPERIMENT_FORMAT = "llm-project-experiment"
EXPERIMENT_VERSION = 1


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = output.name
            json.dump(payload, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _model_config(args: argparse.Namespace) -> dict[str, int | float]:
    return {
        "vocab_size": args.vocab_size,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "context_length": args.context_length,
        "dropout": args.dropout,
    }


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = Path(args.dataset_dir)
    tokenizer_path = Path(args.tokenizer)
    run_dir = Path(args.run_dir)
    metadata = json.loads(
        (dataset_dir / "metadata.json").read_text(encoding="utf-8")
    )
    train_text_path = dataset_dir / metadata["train"]["filename"]
    validation_text_path = dataset_dir / metadata["validation"]["filename"]
    tokenizer = BytePairTokenizer.load(tokenizer_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    train_tokens = load_token_cache(
        Path(args.cache_dir) / "train_tokens.pt",
        train_text_path,
        tokenizer_path,
        "train",
    )
    validation_tokens = load_token_cache(
        Path(args.cache_dir) / "validation_tokens.pt",
        validation_text_path,
        tokenizer_path,
        "validation",
    )

    model_config = _model_config(args)
    if model_config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError(
            f"model vocab size {model_config['vocab_size']} does not match "
            f"tokenizer vocab size {tokenizer.vocab_size}"
        )
    config = TrainingConfig(
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        total_steps=args.steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        max_checkpoints=args.max_checkpoints,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
    )
    torch.manual_seed(config.seed)
    model = DecoderOnlyTransformer(**model_config)
    trainer = Trainer(
        model=model,
        train_tokens=train_tokens,
        validation_tokens=validation_tokens,
        config=config,
        run_dir=run_dir,
        tokenizer_fingerprint=tokenizer_hash,
        resume_from=args.resume,
    )

    previous_summary_path = run_dir / "run_summary.json"
    previous_summary = (
        json.loads(previous_summary_path.read_text(encoding="utf-8"))
        if previous_summary_path.is_file()
        else {}
    )
    baseline_validation_loss = previous_summary.get(
        "baseline_validation_loss"
    )
    if trainer.global_step == 0:
        baseline_validation_loss = trainer.evaluate()

    history = trainer.train(
        max_session_seconds=args.max_session_seconds,
        stop_file=args.stop_file,
    )
    final_validation_loss = trainer.evaluate()
    validation_text = validation_text_path.read_text(encoding="utf-8")
    prompt = validation_text[: args.prompt_characters]
    generated_ids = generate_tokens(
        trainer.model,
        tokenizer.encode(prompt),
        max_new_tokens=args.generation_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=tokenizer.eos_id,
        seed=args.seed + 1,
    )
    generation_payload = {
        "prompt": prompt,
        "generated_text": tokenizer.decode(generated_ids),
        "generated_token_count": len(generated_ids) - len(tokenizer.encode(prompt)),
        "sampling": {
            "max_new_tokens": args.generation_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed + 1,
        },
        "checkpoint": Trainer.latest_checkpoint_path(run_dir).name,
    }
    write_json_atomic(run_dir / "generation.json", generation_payload)

    summary = {
        "format": EXPERIMENT_FORMAT,
        "format_version": EXPERIMENT_VERSION,
        "model": model_config,
        "parameters": model.parameter_count,
        "training": asdict(config),
        "dataset": metadata.get("sources", [metadata["source"]]),
        "dataset_fingerprint": trainer.dataset_fingerprint,
        "tokenizer_sha256": tokenizer_hash,
        "baseline_validation_loss": baseline_validation_loss,
        "final_validation_loss": final_validation_loss,
        "completed_steps": trainer.global_step,
        "last_session_metrics": history[-1] if history else trainer.last_metrics,
        "generation_file": "generation.json",
        "checkpoint": Trainer.latest_checkpoint_path(run_dir).name,
    }
    write_json_atomic(run_dir / "run_summary.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--max-checkpoints", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--max-session-seconds", type=float)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--prompt-characters", type=int, default=100)
    parser.add_argument("--generation-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.prompt_characters < 1:
        parser.error("--prompt-characters must be positive")
    if args.generation_tokens < 0:
        parser.error("--generation-tokens cannot be negative")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    return args


def main() -> None:
    summary = run_experiment(_parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

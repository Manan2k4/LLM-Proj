"""Evaluate and sample from an existing full-state training checkpoint."""

import argparse
import json
from pathlib import Path
from typing import Any

from llm_project.experiment import write_json_atomic
from llm_project.generation import generate_tokens
from llm_project.model import DecoderOnlyTransformer
from llm_project.token_cache import load_token_cache
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import Trainer, TrainingConfig, sha256_file


def load_prompt_suite(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as source:
        prompts = json.load(source)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompt suite must be a non-empty JSON array")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("every evaluation prompt must be a non-empty string")
    return prompts


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    run_summary = json.loads(
        (run_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else run_dir / run_summary["checkpoint"]
    )
    dataset_dir = Path(args.dataset_dir)
    tokenizer_path = Path(args.tokenizer)
    metadata = json.loads(
        (dataset_dir / "metadata.json").read_text(encoding="utf-8")
    )
    tokenizer = BytePairTokenizer.load(tokenizer_path)
    train_tokens = load_token_cache(
        Path(args.cache_dir) / "train_tokens.pt",
        dataset_dir / metadata["train"]["filename"],
        tokenizer_path,
        "train",
    )
    validation_tokens = load_token_cache(
        Path(args.cache_dir) / "validation_tokens.pt",
        dataset_dir / metadata["validation"]["filename"],
        tokenizer_path,
        "validation",
    )
    model = DecoderOnlyTransformer(**run_summary["model"])
    trainer = Trainer(
        model=model,
        train_tokens=train_tokens,
        validation_tokens=validation_tokens,
        config=TrainingConfig(**run_summary["training"]),
        run_dir=run_dir,
        tokenizer_fingerprint=sha256_file(tokenizer_path),
        resume_from=checkpoint_path,
    )
    validation_loss = trainer.evaluate(batches=args.eval_batches)
    if args.prompts_file is not None:
        prompts = load_prompt_suite(args.prompts_file)
    elif args.prompt is not None:
        prompts = [args.prompt]
    else:
        prompts = [
            (
                dataset_dir / metadata["validation"]["filename"]
            ).read_text(encoding="utf-8")[: args.prompt_characters]
        ]
    samples = []
    for index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt)
        generated_ids = generate_tokens(
            trainer.model,
            prompt_ids,
            max_new_tokens=args.generation_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=tokenizer.eos_id,
            seed=args.seed + index,
        )
        samples.append(
            {
                "prompt": prompt,
                "generated_text": tokenizer.decode(generated_ids),
                "generated_token_count": len(generated_ids) - len(prompt_ids),
                "seed": args.seed + index,
            }
        )
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "step": trainer.global_step,
        "validation_loss": validation_loss,
        "prompt": samples[0]["prompt"],
        "generated_text": samples[0]["generated_text"],
        "generated_token_count": samples[0]["generated_token_count"],
        "samples": samples,
        "sampling": {
            "max_new_tokens": args.generation_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
        },
    }
    output_path = (
        Path(args.output)
        if args.output is not None
        else run_dir / "checkpoint_evaluation.json"
    )
    write_json_atomic(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--prompt")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prompt-characters", type=int, default=100)
    parser.add_argument("--generation-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if args.eval_batches < 1:
        parser.error("--eval-batches must be positive")
    if args.prompt_characters < 1:
        parser.error("--prompt-characters must be positive")
    if args.prompt is not None and args.prompts_file is not None:
        parser.error("--prompt and --prompts-file cannot be used together")
    if args.generation_tokens < 0:
        parser.error("--generation-tokens cannot be negative")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    print(json.dumps(evaluate_checkpoint(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

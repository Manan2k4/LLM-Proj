"""Measure model-size throughput and CUDA memory on identical token batches."""

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

import torch

from llm_project.model import DecoderOnlyTransformer
from llm_project.token_cache import load_token_cache
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import Trainer, TrainingConfig, sha256_file
from llm_project.experiment import write_json_atomic


def _measure_model(
    *,
    name: str,
    model_dimensions: dict[str, int],
    train_tokens: torch.Tensor,
    validation_tokens: torch.Tensor,
    tokenizer_hash: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    run_dir = output_dir / name
    torch.manual_seed(args.seed)
    model = DecoderOnlyTransformer(
        vocab_size=args.vocab_size,
        d_model=model_dimensions["d_model"],
        n_heads=model_dimensions["n_heads"],
        n_layers=model_dimensions["n_layers"],
        context_length=args.sequence_length,
        dropout=0.0,
    )
    config = TrainingConfig(
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=0,
        total_steps=args.warmup_steps + args.measured_steps,
        eval_interval=args.warmup_steps + args.measured_steps + 1,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.warmup_steps + args.measured_steps + 1,
        max_checkpoints=2,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        train_tokens=train_tokens,
        validation_tokens=validation_tokens,
        config=config,
        run_dir=run_dir,
        tokenizer_fingerprint=tokenizer_hash,
    )
    baseline_validation_loss = trainer.evaluate()
    trainer.train(max_steps=args.warmup_steps)

    allocated_before = None
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
        allocated_before = torch.cuda.memory_allocated(trainer.device)
        torch.cuda.reset_peak_memory_stats(trainer.device)

    measured_metrics = trainer.train(max_steps=args.measured_steps)
    if trainer.device.type == "cuda":
        torch.cuda.synchronize(trainer.device)
        peak_allocated = torch.cuda.max_memory_allocated(trainer.device)
        peak_reserved = torch.cuda.max_memory_reserved(trainer.device)
        incremental_peak = max(0, peak_allocated - allocated_before)
        device_name = torch.cuda.get_device_name(trainer.device)
    else:
        peak_allocated = None
        peak_reserved = None
        incremental_peak = None
        device_name = str(trainer.device)

    rates = [float(metrics["tokens_per_second"]) for metrics in measured_metrics]
    return {
        "name": name,
        "model": {
            "d_model": model_dimensions["d_model"],
            "n_heads": model_dimensions["n_heads"],
            "n_layers": model_dimensions["n_layers"],
            "context_length": args.sequence_length,
            "parameters": model.parameter_count,
        },
        "training": {
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "precision": args.precision,
            "device": str(trainer.device),
            "device_name": device_name,
            "warmup_steps": args.warmup_steps,
            "measured_steps": len(measured_metrics),
        },
        "baseline_validation_loss": baseline_validation_loss,
        "final_validation_loss": (
            measured_metrics[-1].get("validation_loss")
            if measured_metrics
            else None
        ),
        "median_tokens_per_second": statistics.median(rates) if rates else None,
        "tokens_per_second_by_step": rates,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "incremental_peak_cuda_allocated_bytes": incremental_peak,
        "checkpoint": Trainer.latest_checkpoint_path(run_dir).name,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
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
    args.vocab_size = tokenizer.vocab_size
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    measurements = [
        _measure_model(
            name="baseline",
            model_dimensions={"d_model": 128, "n_heads": 4, "n_layers": 4},
            train_tokens=train_tokens,
            validation_tokens=validation_tokens,
            tokenizer_hash=sha256_file(tokenizer_path),
            output_dir=output_dir,
            args=args,
        ),
        _measure_model(
            name="larger",
            model_dimensions={"d_model": 192, "n_heads": 6, "n_layers": 6},
            train_tokens=train_tokens,
            validation_tokens=validation_tokens,
            tokenizer_hash=sha256_file(tokenizer_path),
            output_dir=output_dir,
            args=args,
        ),
    ]
    baseline_rate = measurements[0]["median_tokens_per_second"]
    larger_rate = measurements[1]["median_tokens_per_second"]
    baseline_memory = measurements[0]["peak_cuda_allocated_bytes"]
    larger_memory = measurements[1]["peak_cuda_allocated_bytes"]
    result = {
        "format": "llm-project-scaling-benchmark",
        "format_version": 1,
        "benchmark_config": {
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "device": args.device,
            "precision": args.precision,
            "timing": "CUDA synchronized; median per-update throughput",
            "memory": (
                "CUDA peak allocated/reserved after warmup; includes model, "
                "optimizer, measured updates, and final validation"
            ),
        },
        "dataset": metadata.get("sources", [metadata["source"]]),
        "split_sha256": {
            "train": metadata["train"]["sha256"],
            "validation": metadata["validation"]["sha256"],
        },
        "comparison": {
            "larger_to_baseline_throughput_ratio": (
                larger_rate / baseline_rate
                if baseline_rate and larger_rate
                else None
            ),
            "larger_to_baseline_peak_allocated_memory_ratio": (
                larger_memory / baseline_memory
                if baseline_memory and larger_memory
                else None
            ),
        },
        "measurements": measurements,
    }
    write_json_atomic(output_dir / "scaling_results.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measured-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.warmup_steps < 1 or args.measured_steps < 1:
        parser.error("warmup and measured steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    result = run_benchmark(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

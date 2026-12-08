"""Inspect recent metrics and checkpoints for a training run."""

import argparse
import json
from pathlib import Path
from typing import Any

from llm_project.training import Trainer


def inspect_run(run_dir: str | Path, tail: int = 10) -> dict[str, Any]:
    if tail < 1:
        raise ValueError("tail must be positive")
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"training run directory does not exist: {run_dir}")
    metrics_path = run_dir / "metrics.jsonl"
    records: list[dict[str, Any]] = []
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as metrics_file:
            for line_number, line in enumerate(metrics_file, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"invalid JSON in {metrics_path} at line {line_number}"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(
                        f"expected a JSON object in {metrics_path} "
                        f"at line {line_number}"
                    )
                records.append(record)
    checkpoint_paths = sorted(
        run_dir.glob("checkpoint_step_*.pt"),
        key=lambda path: path.name,
    )
    if not metrics_path.is_file() and not checkpoint_paths:
        raise FileNotFoundError(
            f"training run has no metrics or checkpoints: {run_dir}"
        )
    latest = Trainer.latest_checkpoint_path(run_dir)
    return {
        "run_dir": str(run_dir),
        "metrics_count": len(records),
        "latest_metrics": records[-tail:],
        "checkpoints": [path.name for path in checkpoint_paths],
        "latest_checkpoint": latest.name if latest is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tail", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(inspect_run(args.run_dir, args.tail), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

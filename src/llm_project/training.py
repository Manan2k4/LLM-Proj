"""Training, evaluation, metrics, and full-state checkpointing."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import signal
import tempfile
import threading
import time
from typing import Literal
import zipfile
import warnings

import numpy as np
import torch
from torch.nn import functional as F

from llm_project.model import DecoderOnlyTransformer


CHECKPOINT_FORMAT_VERSION = 1


class CheckpointIntegrityError(RuntimeError):
    """A checkpoint cannot be read or does not contain a valid state."""


class CheckpointCompatibilityError(RuntimeError):
    """A checkpoint belongs to a different run configuration or dataset."""


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 4
    sequence_length: int = 128
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 10
    total_steps: int = 1000
    min_learning_rate_ratio: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    checkpoint_interval: int = 100
    max_checkpoints: int = 2
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["fp32", "fp16"] = "fp32"
    seed: int = 42

    def __post_init__(self) -> None:
        positive_values = {
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "total_steps": self.total_steps,
            "eval_interval": self.eval_interval,
            "eval_batches": self.eval_batches,
            "checkpoint_interval": self.checkpoint_interval,
        }
        for name, value in positive_values.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0 or self.warmup_steps > self.total_steps:
            raise ValueError("warmup_steps must be between zero and total_steps")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in [0, 1]")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.max_checkpoints < 2:
            raise ValueError("max_checkpoints must be at least 2")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if self.precision not in ("fp32", "fp16"):
            raise ValueError("precision must be 'fp32' or 'fp16'")


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 fingerprint for a local artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_stream(tokens: torch.Tensor | list[int], name: str) -> torch.Tensor:
    stream = torch.as_tensor(tokens, dtype=torch.long, device="cpu").flatten().contiguous()
    if stream.numel() == 0:
        raise ValueError(f"{name} token stream must not be empty")
    return stream


def _fingerprint_datasets(
    train_tokens: torch.Tensor,
    validation_tokens: torch.Tensor,
) -> str:
    digest = hashlib.sha256()
    for name, stream in (("train", train_tokens), ("validation", validation_tokens)):
        digest.update(name.encode("ascii"))
        digest.update(stream.numel().to_bytes(8, byteorder="little"))
        digest.update(stream.numpy().tobytes())
    return digest.hexdigest()


class Trainer:
    """Train a decoder-only model on in-memory token streams.

    Training steps count optimizer updates; each update consumes the configured
    number of gradient-accumulation microbatches.
    """

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        train_tokens: torch.Tensor | list[int],
        validation_tokens: torch.Tensor | list[int],
        config: TrainingConfig,
        run_dir: str | Path,
        tokenizer_fingerprint: str,
        resume_from: str | Path | Literal["latest"] | None = None,
    ) -> None:
        if not tokenizer_fingerprint:
            raise ValueError("tokenizer_fingerprint must not be empty")
        if config.sequence_length > model.context_length:
            raise ValueError("sequence_length exceeds the model context length")

        self.train_tokens = _token_stream(train_tokens, "training")
        self.validation_tokens = _token_stream(validation_tokens, "validation")
        for name, stream in (
            ("training", self.train_tokens),
            ("validation", self.validation_tokens),
        ):
            if stream.numel() < config.sequence_length + 1:
                raise ValueError(
                    f"{name} token stream must contain at least "
                    "sequence_length + 1 tokens"
                )
            if stream.min().item() < 0 or stream.max().item() >= model.vocab_size:
                raise ValueError(f"{name} token IDs are outside the model vocabulary")

        self.dataset_fingerprint = _fingerprint_datasets(
            self.train_tokens,
            self.validation_tokens,
        )
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.config = config
        self.run_dir = Path(run_dir)

        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if config.device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(config.device)
        if config.precision == "fp16" and self.device.type != "cuda":
            if config.device != "auto":
                raise ValueError("fp16 precision requires a CUDA device")
            self.use_fp16 = False
            warnings.warn(
                "CUDA is unavailable; using CPU with FP32 instead of requested FP16",
                RuntimeWarning,
            )
        else:
            self.use_fp16 = config.precision == "fp16"

        if self.run_dir.exists() and any(self.run_dir.iterdir()) and resume_from is None:
            raise FileExistsError(
                "run directory is not empty; choose a new directory or explicitly resume"
            )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"

        try:
            self.model = model.to(self.device)
        except torch.cuda.OutOfMemoryError:
            if config.device != "auto" or self.device.type != "cuda":
                raise
            self.device = torch.device("cpu")
            self.use_fp16 = False
            self.model = model.to(self.device)
            warnings.warn(
                "CUDA ran out of memory while placing the model; using CPU FP32",
                RuntimeWarning,
            )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._learning_rate_multiplier,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        random.seed(config.seed)
        np.random.seed(config.seed % (2**32))
        torch.manual_seed(config.seed)
        self.train_generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.validation_generator = torch.Generator(device="cpu").manual_seed(
            config.seed + 1
        )

        self.global_step = 0
        self.microbatches_seen = 0
        self.tokens_seen = 0
        self.consecutive_skipped_updates = 0
        self.last_metrics: dict[str, int | float | str] = {}
        self._known_valid_checkpoints: set[Path] = set()
        self._optimizer_step_started = False
        self._interrupt_requested = False

        if resume_from == "latest":
            self.load_latest_checkpoint()
        elif resume_from is not None:
            self.load_checkpoint(resume_from)

    def _learning_rate_multiplier(self, scheduler_step: int) -> float:
        if self.config.warmup_steps and scheduler_step < self.config.warmup_steps:
            return (scheduler_step + 1) / self.config.warmup_steps
        if self.config.total_steps <= self.config.warmup_steps:
            return self.config.min_learning_rate_ratio
        progress = (scheduler_step - self.config.warmup_steps) / (
            self.config.total_steps - self.config.warmup_steps
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_learning_rate_ratio + (
            1.0 - self.config.min_learning_rate_ratio
        ) * cosine

    def _sample_batch(
        self,
        stream: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        last_start = stream.numel() - self.config.sequence_length - 1
        starts = torch.randint(
            0,
            last_start + 1,
            (self.config.batch_size,),
            generator=generator,
        ).tolist()
        windows = torch.stack(
            [
                stream[start : start + self.config.sequence_length + 1]
                for start in starts
            ]
        )
        input_ids = windows[:, :-1].to(self.device)
        targets = windows[:, 1:].to(self.device)
        return input_ids, targets

    def _autocast(self):
        if self.use_fp16:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _loss(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with self._autocast():
            logits = self.model(input_ids)
            return F.cross_entropy(
                logits.reshape(-1, self.model.vocab_size),
                targets.reshape(-1),
            )

    @torch.no_grad()
    def evaluate(self, batches: int | None = None) -> float:
        """Return mean next-token loss over a deterministic validation sample."""
        batch_count = self.config.eval_batches if batches is None else batches
        if batch_count < 1:
            raise ValueError("batches must be positive")

        was_training = self.model.training
        self.model.eval()
        try:
            losses = []
            for _ in range(batch_count):
                input_ids, targets = self._sample_batch(
                    self.validation_tokens,
                    self.validation_generator,
                )
                losses.append(float(self._loss(input_ids, targets).item()))
            return sum(losses) / len(losses)
        finally:
            self.model.train(was_training)

    def _optimizer_update(self) -> tuple[float, float, bool, float]:
        self.model.train()
        self._optimizer_step_started = False
        self.optimizer.zero_grad(set_to_none=True)
        learning_rate = self.optimizer.param_groups[0]["lr"]
        accumulated_losses = []
        for _ in range(self.config.gradient_accumulation_steps):
            input_ids, targets = self._sample_batch(
                self.train_tokens,
                self.train_generator,
            )
            loss = self._loss(input_ids, targets)
            accumulated_losses.append(float(loss.detach().item()))
            self.scaler.scale(
                loss / self.config.gradient_accumulation_steps
            ).backward()
            self.microbatches_seen += 1
            self.tokens_seen += (
                self.config.batch_size * self.config.sequence_length
            )

        if self.use_fp16:
            self.scaler.unscale_(self.optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_grad_norm,
        )
        previous_scale = self.scaler.get_scale()
        self._optimizer_step_started = True
        self.scaler.step(self.optimizer)
        self.scaler.update()
        updated = not self.use_fp16 or self.scaler.get_scale() >= previous_scale
        if updated:
            self.scheduler.step()
        return (
            sum(accumulated_losses) / len(accumulated_losses),
            float(gradient_norm.detach().item()),
            updated,
            learning_rate,
        )

    def _can_fallback_to_cpu(self) -> bool:
        return self.config.device == "auto" and self.device.type == "cuda"

    def _fallback_to_cpu(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.model.to("cpu")
        for state in self.optimizer.state.values():
            for name, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[name] = value.to("cpu")
        self.device = torch.device("cpu")
        self.use_fp16 = False
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        torch.cuda.empty_cache()
        warnings.warn(
            "CUDA ran out of memory before the optimizer update; "
            "continuing on CPU with FP32",
            RuntimeWarning,
        )

    def _request_stop(self, signum: int, frame: object) -> None:
        self._interrupt_requested = True

    def _stop_reason(
        self,
        session_started: float,
        max_session_seconds: float | None,
        stop_file: Path | None,
        max_steps_reached: bool,
    ) -> str | None:
        if self._interrupt_requested:
            return "keyboard_interrupt"
        if stop_file is not None and stop_file.exists():
            return "stop_file"
        if (
            max_session_seconds is not None
            and time.monotonic() - session_started >= max_session_seconds
        ):
            return "max_session_duration"
        if max_steps_reached:
            return "max_steps"
        return None

    def train(
        self,
        max_steps: int | None = None,
        max_session_seconds: float | None = None,
        stop_file: str | Path | None = None,
    ) -> list[dict[str, int | float | str]]:
        """Train up to the configured total optimizer steps.

        ``max_steps`` limits this invocation, which is useful for short sessions
        and controlled resume tests. Time limits, stop files, and Ctrl+C are
        checked after a complete optimizer update.
        """
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be positive")
        if max_session_seconds is not None and (
            not math.isfinite(max_session_seconds) or max_session_seconds <= 0.0
        ):
            raise ValueError("max_session_seconds must be finite and positive")
        target_step = self.config.total_steps
        if max_steps is not None:
            target_step = min(target_step, self.global_step + max_steps)
        if target_step <= self.global_step:
            return []

        session_started = time.monotonic()
        stop_path = Path(stop_file) if stop_file is not None else None
        self._interrupt_requested = False
        previous_sigint_handler = None
        handler_installed = False
        if threading.current_thread() is threading.main_thread():
            previous_sigint_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._request_stop)
            handler_installed = True
        history: list[dict[str, int | float | str]] = []
        try:
            if not self._checkpoint_paths(self.run_dir):
                self.save_checkpoint()

            with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
                while self.global_step < target_step:
                    stop_reason = self._stop_reason(
                        session_started,
                        max_session_seconds,
                        stop_path,
                        self.global_step >= target_step,
                    )
                    if stop_reason is not None:
                        self.last_metrics = {
                            "step": self.global_step,
                            "event": "training_stopped",
                            "stop_reason": stop_reason,
                        }
                        metrics_file.write(
                            json.dumps(self.last_metrics, sort_keys=True) + "\n"
                        )
                        metrics_file.flush()
                        self.save_checkpoint()
                        break

                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    started = time.perf_counter()
                    train_generator_state = self.train_generator.get_state()
                    microbatches_before = self.microbatches_seen
                    tokens_before = self.tokens_seen
                    try:
                        train_loss, gradient_norm, updated, learning_rate = (
                            self._optimizer_update()
                        )
                        if self.device.type == "cuda":
                            torch.cuda.synchronize(self.device)
                    except torch.cuda.OutOfMemoryError:
                        if (
                            not self._can_fallback_to_cpu()
                            or self._optimizer_step_started
                        ):
                            raise
                        self.train_generator.set_state(train_generator_state)
                        self.microbatches_seen = microbatches_before
                        self.tokens_seen = tokens_before
                        self._fallback_to_cpu()
                        continue
                    if not updated:
                        self.consecutive_skipped_updates += 1
                        if self.consecutive_skipped_updates >= 10:
                            raise FloatingPointError(
                                "10 consecutive fp16 optimizer updates overflowed"
                            )
                        continue

                    self.consecutive_skipped_updates = 0
                    self.global_step += 1
                    elapsed = max(time.perf_counter() - started, 1e-12)
                    tokens_per_update = (
                        self.config.batch_size
                        * self.config.sequence_length
                        * self.config.gradient_accumulation_steps
                    )
                    metrics: dict[str, int | float | str] = {
                        "step": self.global_step,
                        "train_loss": train_loss,
                        "learning_rate": learning_rate,
                        "gradient_norm": gradient_norm,
                        "tokens_per_second": tokens_per_update / elapsed,
                        "tokens_seen": self.tokens_seen,
                        "device": str(self.device),
                        "precision": "fp16" if self.use_fp16 else "fp32",
                    }

                    if (
                        self.global_step % self.config.eval_interval == 0
                        or self.global_step == target_step
                    ):
                        validation_generator_state = (
                            self.validation_generator.get_state()
                        )
                        try:
                            metrics["validation_loss"] = self.evaluate()
                        except torch.cuda.OutOfMemoryError:
                            if not self._can_fallback_to_cpu():
                                raise
                            self.validation_generator.set_state(
                                validation_generator_state
                            )
                            self._fallback_to_cpu()
                            metrics["device"] = str(self.device)
                            metrics["precision"] = "fp32"
                            metrics["validation_loss"] = self.evaluate()

                    stop_reason = self._stop_reason(
                        session_started,
                        max_session_seconds,
                        stop_path,
                        max_steps is not None and self.global_step >= target_step,
                    )
                    if stop_reason is not None:
                        metrics["stop_reason"] = stop_reason
                    self.last_metrics = metrics
                    metrics_file.write(json.dumps(metrics, sort_keys=True) + "\n")
                    metrics_file.flush()
                    history.append(metrics)

                    if (
                        self.global_step % self.config.checkpoint_interval == 0
                        or self.global_step == target_step
                        or stop_reason is not None
                    ):
                        self.save_checkpoint()
                    if stop_reason is not None:
                        break
        finally:
            if handler_installed:
                signal.signal(signal.SIGINT, previous_sigint_handler)

        return history

    def _checkpoint_state(self) -> dict:
        numpy_name, numpy_keys, numpy_position, has_gaussian, cached_gaussian = (
            np.random.get_state()
        )
        return {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "training_config": asdict(self.config),
            "dataset_fingerprint": self.dataset_fingerprint,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "global_step": self.global_step,
            "microbatches_seen": self.microbatches_seen,
            "tokens_seen": self.tokens_seen,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "last_metrics": self.last_metrics,
            "effective_device": str(self.device),
            "effective_precision": "fp16" if self.use_fp16 else "fp32",
            "rng": {
                "python": random.getstate(),
                "numpy": {
                    "name": numpy_name,
                    "keys": torch.from_numpy(numpy_keys.copy()),
                    "position": numpy_position,
                    "has_gaussian": has_gaussian,
                    "cached_gaussian": cached_gaussian,
                },
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else []
                ),
                "train_generator": self.train_generator.get_state(),
                "validation_generator": self.validation_generator.get_state(),
            },
        }

    def save_checkpoint(self) -> Path:
        """Atomically save and verify a full checkpoint, retaining recent valid files."""
        destination = self.run_dir / f"checkpoint_step_{self.global_step:08d}.pt"
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=self.run_dir,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = output.name
                torch.save(self._checkpoint_state(), output)
                output.flush()
                os.fsync(output.fileno())

            verified = self._read_checkpoint(Path(temporary_path))
            if verified["global_step"] != self.global_step:
                raise CheckpointIntegrityError(
                    "temporary checkpoint verification found the wrong step"
                )
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

        self._known_valid_checkpoints.add(destination)
        self._prune_checkpoints()
        return destination

    def _prune_checkpoints(self) -> None:
        known = sorted(
            (path for path in self._known_valid_checkpoints if path.exists()),
            key=self._step_from_path,
        )
        for old_path in known[: -self.config.max_checkpoints]:
            old_path.unlink()
            self._known_valid_checkpoints.discard(old_path)

    @staticmethod
    def _step_from_path(path: Path) -> int:
        try:
            return int(path.stem.rsplit("_", maxsplit=1)[1])
        except (IndexError, ValueError) as error:
            raise ValueError(f"invalid checkpoint filename: {path.name}") from error

    @classmethod
    def _checkpoint_paths(cls, run_dir: Path) -> list[Path]:
        paths = list(run_dir.glob("checkpoint_step_*.pt"))
        return sorted(paths, key=cls._step_from_path, reverse=True)

    @classmethod
    def latest_checkpoint_path(cls, run_dir: str | Path) -> Path:
        paths = cls._checkpoint_paths(Path(run_dir))
        if not paths:
            raise FileNotFoundError(f"no checkpoints found in {run_dir}")
        return paths[0]

    @staticmethod
    def _read_checkpoint(path: Path) -> dict:
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        except (
            EOFError,
            IndexError,
            OSError,
            RuntimeError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
        ) as error:
            raise CheckpointIntegrityError(
                f"checkpoint is unreadable: {path}"
            ) from error
        required = {
            "format_version",
            "training_config",
            "dataset_fingerprint",
            "tokenizer_fingerprint",
            "global_step",
            "microbatches_seen",
            "tokens_seen",
            "model",
            "optimizer",
            "scheduler",
            "scaler",
            "last_metrics",
            "effective_device",
            "effective_precision",
            "rng",
        }
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise CheckpointIntegrityError(
                f"checkpoint is missing required state: {path}"
            )
        rng = checkpoint["rng"]
        if not isinstance(rng, dict) or not {
            "python",
            "numpy",
            "torch_cpu",
            "torch_cuda",
            "train_generator",
            "validation_generator",
        }.issubset(rng):
            raise CheckpointIntegrityError(
                f"checkpoint is missing random-number-generator state: {path}"
            )
        numpy_rng = rng["numpy"]
        if not isinstance(numpy_rng, dict) or not {
            "name",
            "keys",
            "position",
            "has_gaussian",
            "cached_gaussian",
        }.issubset(numpy_rng):
            raise CheckpointIntegrityError(
                f"checkpoint has invalid NumPy random state: {path}"
            )
        return checkpoint

    def _validate_checkpoint(self, checkpoint: dict) -> None:
        if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
            raise CheckpointCompatibilityError(
                "checkpoint format version is not supported"
            )
        if checkpoint["training_config"] != asdict(self.config):
            raise CheckpointCompatibilityError(
                "training configuration differs from the checkpoint"
            )
        if checkpoint["dataset_fingerprint"] != self.dataset_fingerprint:
            raise CheckpointCompatibilityError(
                "tokenized dataset fingerprint differs from the checkpoint"
            )
        if checkpoint["tokenizer_fingerprint"] != self.tokenizer_fingerprint:
            raise CheckpointCompatibilityError(
                "tokenizer fingerprint differs from the checkpoint"
            )
        checkpoint_model = checkpoint["model"]
        current_model = self.model.state_dict()
        if not isinstance(checkpoint_model, dict) or set(checkpoint_model) != set(
            current_model
        ):
            raise CheckpointCompatibilityError(
                "model parameters differ from the checkpoint"
            )
        if any(not isinstance(value, torch.Tensor) for value in checkpoint_model.values()):
            raise CheckpointIntegrityError("checkpoint model state contains non-tensors")
        if any(
            checkpoint_model[name].shape != current_model[name].shape
            for name in current_model
        ):
            raise CheckpointCompatibilityError(
                "model dimensions differ from the checkpoint"
            )
        if not isinstance(checkpoint["global_step"], int) or checkpoint[
            "global_step"
        ] < 0:
            raise CheckpointIntegrityError("checkpoint has an invalid global step")
        for name in ("microbatches_seen", "tokens_seen"):
            if not isinstance(checkpoint[name], int) or checkpoint[name] < 0:
                raise CheckpointIntegrityError(f"checkpoint has invalid {name}")

    def _restore_checkpoint(self, checkpoint: dict, path: Path) -> None:
        self._validate_checkpoint(checkpoint)
        if (
            path.name.startswith("checkpoint_step_")
            and checkpoint["global_step"] != self._step_from_path(path)
        ):
            raise CheckpointIntegrityError(
                f"checkpoint step does not match its filename: {path.name}"
            )
        self.model.load_state_dict(checkpoint["model"], strict=True)
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.scaler.load_state_dict(checkpoint["scaler"])
        except (KeyError, RuntimeError, ValueError) as error:
            raise CheckpointCompatibilityError(
                "optimizer or scheduler state is incompatible"
            ) from error

        self.global_step = checkpoint["global_step"]
        self.microbatches_seen = checkpoint["microbatches_seen"]
        self.tokens_seen = checkpoint["tokens_seen"]
        self.last_metrics = checkpoint["last_metrics"]

        rng = checkpoint["rng"]
        random.setstate(rng["python"])
        numpy_state = rng["numpy"]
        np.random.set_state(
            (
                numpy_state["name"],
                numpy_state["keys"].numpy().astype(np.uint32, copy=False),
                numpy_state["position"],
                numpy_state["has_gaussian"],
                numpy_state["cached_gaussian"],
            )
        )
        torch.set_rng_state(rng["torch_cpu"])
        self.train_generator.set_state(rng["train_generator"])
        self.validation_generator.set_state(rng["validation_generator"])
        cuda_states = rng["torch_cuda"]
        if self.device.type == "cuda" and cuda_states:
            if len(cuda_states) != torch.cuda.device_count():
                raise CheckpointCompatibilityError(
                    "checkpoint CUDA RNG state count differs from this machine"
                )
            torch.cuda.set_rng_state_all(cuda_states)

        if path.parent.resolve() == self.run_dir.resolve():
            self._known_valid_checkpoints.add(path)

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint_path = Path(path)
        checkpoint = self._read_checkpoint(checkpoint_path)
        self._restore_checkpoint(checkpoint, checkpoint_path)

    def load_latest_checkpoint(self) -> Path:
        """Restore the newest valid checkpoint, falling back past corrupt files."""
        paths = self._checkpoint_paths(self.run_dir)
        if not paths:
            raise FileNotFoundError(f"no checkpoints found in {self.run_dir}")

        failures = []
        for path in paths:
            try:
                checkpoint = self._read_checkpoint(path)
                self._restore_checkpoint(checkpoint, path)
            except CheckpointIntegrityError as error:
                failures.append(f"{path.name}: {error}")
                continue
            return path

        details = "; ".join(failures)
        raise RuntimeError(
            f"no valid checkpoint found in {self.run_dir}; refusing to start fresh. "
            f"{details}"
        )

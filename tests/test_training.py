import hashlib
import json
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from llm_project.model import DecoderOnlyTransformer
from llm_project.inspect_run import inspect_run
from llm_project.training import (
    CheckpointCompatibilityError,
    Trainer,
    TrainingConfig,
)


class TrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.config = TrainingConfig(
            batch_size=2,
            sequence_length=4,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            weight_decay=0.0,
            warmup_steps=1,
            total_steps=4,
            min_learning_rate_ratio=0.1,
            max_grad_norm=1.0,
            eval_interval=2,
            eval_batches=2,
            checkpoint_interval=2,
            max_checkpoints=2,
            device="cpu",
            seed=123,
        )
        self.train_tokens = torch.arange(400, dtype=torch.long) % 17
        self.validation_tokens = torch.arange(200, dtype=torch.long) % 17
        self.tokenizer_fingerprint = hashlib.sha256(b"test-tokenizer").hexdigest()

    def make_trainer(
        self,
        run_dir: Path,
        model_seed: int = 101,
        resume_from: str | Path | None = None,
        train_tokens: torch.Tensor | None = None,
        config: TrainingConfig | None = None,
    ) -> Trainer:
        torch.manual_seed(model_seed)
        model = DecoderOnlyTransformer(
            vocab_size=17,
            d_model=8,
            n_heads=2,
            n_layers=1,
            context_length=4,
            dropout=0.0,
        )
        return Trainer(
            model=model,
            train_tokens=self.train_tokens if train_tokens is None else train_tokens,
            validation_tokens=self.validation_tokens,
            config=self.config if config is None else config,
            run_dir=run_dir,
            tokenizer_fingerprint=self.tokenizer_fingerprint,
            resume_from=resume_from,
        )

    def test_training_evaluates_logs_and_retains_two_checkpoints(self) -> None:
        trainer = self.make_trainer(self.root / "experiment")
        initial_weights = {
            name: tensor.detach().clone()
            for name, tensor in trainer.model.state_dict().items()
        }

        history = trainer.train()

        self.assertEqual(trainer.global_step, 4)
        self.assertEqual(len(history), 4)
        self.assertAlmostEqual(history[0]["learning_rate"], self.config.learning_rate)
        self.assertIn("validation_loss", history[1])
        self.assertIn("validation_loss", history[3])
        self.assertTrue(
            any(
                not torch.equal(initial_weights[name], tensor)
                for name, tensor in trainer.model.state_dict().items()
            )
        )
        logged_metrics = [
            json.loads(line)
            for line in trainer.metrics_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(logged_metrics), 4)
        checkpoint_paths = list(trainer.run_dir.glob("checkpoint_step_*.pt"))
        self.assertEqual(len(checkpoint_paths), 2)
        self.assertEqual(Trainer.latest_checkpoint_path(trainer.run_dir).name,
                         "checkpoint_step_00000004.pt")

    def test_resume_restores_training_state_and_continues_identically(self) -> None:
        split_run = self.root / "split"
        partial = self.make_trainer(split_run)
        partial.train(max_steps=2)

        resumed = self.make_trainer(
            split_run,
            model_seed=999,
            resume_from="latest",
        )
        resumed.train()

        continuous = self.make_trainer(self.root / "continuous")
        continuous.train()

        self.assertEqual(resumed.global_step, 4)
        for name, expected in continuous.model.state_dict().items():
            torch.testing.assert_close(resumed.model.state_dict()[name], expected)
        self.assertEqual(
            resumed.optimizer.state_dict()["state"].keys(),
            continuous.optimizer.state_dict()["state"].keys(),
        )

    def test_latest_checkpoint_falls_back_when_newest_is_corrupted(self) -> None:
        run_dir = self.root / "fallback"
        trainer = self.make_trainer(run_dir)
        trainer.train()
        latest = Trainer.latest_checkpoint_path(run_dir)
        latest.write_bytes(b"truncated checkpoint")

        restored = self.make_trainer(run_dir, resume_from="latest")

        self.assertEqual(restored.global_step, 2)

    def test_resume_rejects_a_different_dataset(self) -> None:
        run_dir = self.root / "compatibility"
        trainer = self.make_trainer(run_dir)
        trainer.train(max_steps=1)
        changed_tokens = self.train_tokens.clone()
        changed_tokens[0] = (changed_tokens[0] + 1) % 17

        with self.assertRaisesRegex(
            CheckpointCompatibilityError,
            "dataset fingerprint differs",
        ):
            self.make_trainer(
                run_dir,
                resume_from="latest",
                train_tokens=changed_tokens,
            )

    def test_existing_run_is_not_overwritten_without_explicit_resume(self) -> None:
        run_dir = self.root / "no-overwrite"
        self.make_trainer(run_dir).train(max_steps=1)

        with self.assertRaisesRegex(FileExistsError, "explicitly resume"):
            self.make_trainer(run_dir)

    def test_evaluation_returns_finite_loss_without_changing_training_mode(self) -> None:
        trainer = self.make_trainer(self.root / "evaluation")
        trainer.model.train()

        validation_loss = trainer.evaluate(batches=2)

        self.assertTrue(torch.isfinite(torch.tensor(validation_loss)).item())
        self.assertTrue(trainer.model.training)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_auto_device_retries_on_cpu_after_pre_update_cuda_oom(self) -> None:
        config = TrainingConfig(
            batch_size=2,
            sequence_length=4,
            gradient_accumulation_steps=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            warmup_steps=0,
            total_steps=1,
            eval_interval=1,
            eval_batches=1,
            checkpoint_interval=1,
            max_checkpoints=2,
            device="auto",
            precision="fp16",
            seed=123,
        )
        trainer = self.make_trainer(
            self.root / "fallback",
            config=config,
        )
        self.assertEqual(str(trainer.device), "cuda")
        original_update = trainer._optimizer_update
        attempts = 0

        def fail_once():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise torch.cuda.OutOfMemoryError("simulated pre-update failure")
            return original_update()

        with patch.object(trainer, "_optimizer_update", side_effect=fail_once):
            with self.assertWarnsRegex(RuntimeWarning, "continuing on CPU"):
                metrics = trainer.train(max_steps=1)

        self.assertEqual(str(trainer.device), "cpu")
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(metrics[-1]["device"], "cpu")
        self.assertEqual(metrics[-1]["precision"], "fp32")

    def test_stop_file_requested_during_update_stops_after_checkpointing(self) -> None:
        run_dir = self.root / "stop-file"
        stop_file = self.root / "STOP"
        trainer = self.make_trainer(run_dir)
        original_update = trainer._optimizer_update

        def update_then_request_stop():
            result = original_update()
            stop_file.touch()
            return result

        with patch.object(
            trainer,
            "_optimizer_update",
            side_effect=update_then_request_stop,
        ):
            history = trainer.train(stop_file=stop_file)

        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(history[0]["stop_reason"], "stop_file")
        self.assertTrue(
            (run_dir / "checkpoint_step_00000001.pt").is_file()
        )

    def test_ctrl_c_request_finishes_the_current_update(self) -> None:
        trainer = self.make_trainer(self.root / "ctrl-c")
        original_update = trainer._optimizer_update

        def update_then_interrupt():
            result = original_update()
            signal.raise_signal(signal.SIGINT)
            return result

        with patch.object(
            trainer,
            "_optimizer_update",
            side_effect=update_then_interrupt,
        ):
            history = trainer.train()

        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(history[0]["stop_reason"], "keyboard_interrupt")
        self.assertTrue(
            (trainer.run_dir / "checkpoint_step_00000001.pt").is_file()
        )

    def test_expired_session_duration_checkpoints_without_an_update(self) -> None:
        trainer = self.make_trainer(self.root / "time-limit")

        history = trainer.train(max_session_seconds=1e-12)

        self.assertEqual(trainer.global_step, 0)
        self.assertEqual(history, [])
        self.assertEqual(
            trainer.last_metrics["stop_reason"],
            "max_session_duration",
        )
        self.assertIsNotNone(Trainer.latest_checkpoint_path(trainer.run_dir))

    def test_session_duration_must_be_finite_and_positive(self) -> None:
        trainer = self.make_trainer(self.root / "invalid-time-limit")

        with self.assertRaisesRegex(ValueError, "finite and positive"):
            trainer.train(max_session_seconds=float("nan"))


    def test_run_inspection_reports_recent_metrics_and_checkpoint(self) -> None:
        trainer = self.make_trainer(self.root / "inspection")
        trainer.train(max_steps=1)

        progress = inspect_run(trainer.run_dir, tail=1)

        self.assertEqual(progress["metrics_count"], 1)
        self.assertEqual(progress["latest_metrics"][0]["step"], 1)
        self.assertEqual(
            progress["latest_checkpoint"],
            "checkpoint_step_00000001.pt",
        )

    def test_run_inspection_rejects_a_missing_run_directory(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "run directory does not exist"):
            inspect_run(self.root / "missing-run")


if __name__ == "__main__":
    unittest.main()

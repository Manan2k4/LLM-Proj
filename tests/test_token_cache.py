import json
import tempfile
import unittest
from pathlib import Path

import torch

from llm_project.corpus import prepare_corpus
from llm_project.token_cache import create_token_caches, load_token_cache
from llm_project.tokenizer import BytePairTokenizer


class TokenCacheTests(unittest.TestCase):
    def test_round_trip_cache_and_detect_changed_source_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_path = root / "raw.txt"
            raw_path.write_text(
                "First paragraph with enough text.\n\n"
                "Second paragraph has enough text.\n\n"
                "Third paragraph provides validation text.\n",
                encoding="utf-8",
            )
            dataset_dir = root / "processed"
            prepare_corpus(
                raw_path,
                dataset_dir,
                source_title="Test work",
                source_url="https://example.invalid/text",
                license_name="Test license",
                license_url="https://example.invalid/license",
            )
            tokenizer_path = root / "tokenizer.json"
            BytePairTokenizer.train(
                [dataset_dir.joinpath("train.txt").read_text(encoding="utf-8")],
                vocab_size=300,
            ).save(tokenizer_path)
            caches = create_token_caches(
                dataset_dir,
                tokenizer_path,
                root / "cache",
            )
            metadata = json.loads(
                (dataset_dir / "metadata.json").read_text(encoding="utf-8")
            )
            train_tokens = load_token_cache(
                caches["train"],
                dataset_dir / metadata["train"]["filename"],
                tokenizer_path,
                "train",
            )

            self.assertEqual(train_tokens.dtype, torch.long)
            self.assertEqual(train_tokens.ndim, 1)
            validation_tokens = load_token_cache(
                caches["validation"],
                dataset_dir / metadata["validation"]["filename"],
                tokenizer_path,
                "validation",
            )
            self.assertGreater(validation_tokens.numel(), 1)

            train_text_path = dataset_dir / metadata["train"]["filename"]
            train_text_path.write_text("changed source text\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match its text file"):
                load_token_cache(
                    caches["train"],
                    train_text_path,
                    tokenizer_path,
                    "train",
                )


if __name__ == "__main__":
    unittest.main()

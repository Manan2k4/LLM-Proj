import json
import tempfile
import unittest
from pathlib import Path

from llm_project.tokenizer import BytePairTokenizer


class BytePairTokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = [
            "hello hello tokenizer\n",
            "hello byte-pair tokenizer\n",
            "hello, world! café 😊\n",
        ] * 4
        self.tokenizer = BytePairTokenizer.train(
            self.corpus,
            vocab_size=300,
            min_pair_frequency=2,
        )

    def test_training_learns_merges_and_respects_vocabulary_limit(self) -> None:
        self.assertGreater(len(self.tokenizer.merges), 0)
        self.assertLessEqual(self.tokenizer.vocab_size, 300)

    def test_byte_fallback_round_trips_unicode_and_unseen_text(self) -> None:
        text = "Unseen: Καλημέρα, 東京 — 🧪\n"

        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_save_and_load_preserve_encoding_and_configuration(self) -> None:
        text = "hello, tokenizer! 😊"
        encoded = self.tokenizer.encode(text)

        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "tokenizer.json"
            self.tokenizer.save(artifact)
            restored = BytePairTokenizer.load(artifact)

        self.assertEqual(restored.encode(text), encoded)
        self.assertEqual(restored.decode(encoded), text)
        self.assertEqual(restored.merges, self.tokenizer.merges)
        self.assertEqual(restored.vocab_size, self.tokenizer.vocab_size)

    def test_eos_padding_and_unknown_special_tokens(self) -> None:
        encoded = self.tokenizer.encode("hello", add_eos=True)
        padded = self.tokenizer.pad(encoded, len(encoded) + 2)

        self.assertEqual(encoded[-1], self.tokenizer.eos_id)
        self.assertEqual(padded[-2:], [self.tokenizer.pad_id] * 2)
        self.assertEqual(self.tokenizer.decode(padded), "hello")
        self.assertEqual(
            self.tokenizer.decode([self.tokenizer.unk_id], skip_special_tokens=False),
            "<unk>",
        )
        self.assertEqual(self.tokenizer.decode([self.tokenizer.unk_id]), "")

    def test_padding_refuses_to_truncate(self) -> None:
        with self.assertRaisesRegex(ValueError, "shorter than the token sequence"):
            self.tokenizer.pad([1, 2, 3], 2)

    def test_decode_rejects_ids_outside_vocabulary(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside this vocabulary"):
            self.tokenizer.decode([self.tokenizer.vocab_size])

    def test_load_rejects_inconsistent_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "tokenizer.json"
            self.tokenizer.save(artifact)
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            payload["vocabulary_hex"][-1] = "00"
            artifact.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "does not match"):
                BytePairTokenizer.load(artifact)


if __name__ == "__main__":
    unittest.main()

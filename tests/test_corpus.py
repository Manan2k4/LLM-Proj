import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from llm_project.corpus import prepare_corpus


class CorpusPreparationTests(unittest.TestCase):
    def test_extracts_boilerplate_and_creates_reproducible_ordered_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_path = root / "raw.txt"
            raw_path.write_text(
                "license preamble\n"
                "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
                "First paragraph.\n\n"
                "Duplicate paragraph.\n\n"
                "duplicate PARAGRAPH.\n\n"
                "Final paragraph.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
                "license footer\n",
                encoding="utf-8",
            )

            first = prepare_corpus(
                raw_path,
                root / "processed",
                source_title="Test work",
                source_url="https://example.invalid/text",
                license_name="Test license",
                license_url="https://example.invalid/license",
                validation_ratio=0.3,
            )
            second = prepare_corpus(
                raw_path,
                root / "processed",
                source_title="Test work",
                source_url="https://example.invalid/text",
                license_name="Test license",
                license_url="https://example.invalid/license",
                validation_ratio=0.3,
            )
            train_text = (root / "processed" / "train.txt").read_text(
                encoding="utf-8"
            )
            validation_text = (
                root / "processed" / "validation.txt"
            ).read_text(encoding="utf-8")
            stored_metadata = json.loads(
                (root / "processed" / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(train_text, "First paragraph.\n\nDuplicate paragraph.\n")
            self.assertEqual(validation_text, "Final paragraph.\n")
            self.assertEqual(first["source"]["license"], "Test license")
            self.assertEqual(
                first["source"]["raw_sha256"],
                hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(first["unique_paragraphs"], 3)
            self.assertEqual(stored_metadata, first)
            self.assertEqual(second, first)

    def test_rejects_missing_or_ambiguous_gutenberg_markers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_path = root / "raw.txt"
            raw_path.write_text(
                "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
                "One paragraph.\n\nTwo paragraphs.\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "incomplete or ambiguous"):
                prepare_corpus(
                    raw_path,
                    root / "processed",
                    source_title="Test work",
                    source_url="https://example.invalid/text",
                    license_name="Test license",
                    license_url="https://example.invalid/license",
                )


if __name__ == "__main__":
    unittest.main()

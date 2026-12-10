import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from llm_project.corpus import prepare_corpus, prepare_corpus_sources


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

    def test_splits_multiple_sources_independently_and_removes_cross_source_dupes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first_path = root / "first.txt"
            second_path = root / "second.txt"
            holdout_path = root / "holdout.txt"
            first_path.write_text(
                "*** START OF THE PROJECT GUTENBERG EBOOK FIRST ***\n"
                "First opening paragraph.\n\n"
                "Shared paragraph.\n\n"
                "First third paragraph.\n\n"
                "First final paragraph.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK FIRST ***\n",
                encoding="utf-8",
            )
            second_path.write_text(
                "*** START OF THE PROJECT GUTENBERG EBOOK SECOND ***\n"
                "Second opening paragraph.\n\n"
                "SHARED PARAGRAPH.\n\n"
                "Second third paragraph.\n\n"
                "Second final paragraph.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK SECOND ***\n",
                encoding="utf-8",
            )
            holdout_path.write_text(
                "*** START OF THE PROJECT GUTENBERG EBOOK HOLDOUT ***\n"
                "Held-out opening paragraph.\n\n"
                "Held-out second paragraph.\n\n"
                "Held-out third paragraph.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK HOLDOUT ***\n",
                encoding="utf-8",
            )
            sources = [
                {
                    "path": first_path,
                    "title": "First",
                    "url": "https://example.invalid/first",
                    "license": "Test",
                    "license_url": "https://example.invalid/license",
                },
                {
                    "path": second_path,
                    "title": "Second",
                    "url": "https://example.invalid/second",
                    "license": "Test",
                    "license_url": "https://example.invalid/license",
                },
                {
                    "path": holdout_path,
                    "title": "Held out",
                    "url": "https://example.invalid/holdout",
                    "license": "Test",
                    "license_url": "https://example.invalid/license",
                    "role": "holdout",
                },
            ]

            metadata = prepare_corpus_sources(
                sources,
                root / "combined",
                validation_ratio=0.25,
            )
            train_text = (root / "combined" / "train.txt").read_text(
                encoding="utf-8"
            )
            validation_text = (
                root / "combined" / "validation.txt"
            ).read_text(encoding="utf-8")

            self.assertEqual(metadata["unique_paragraphs"], 10)
            self.assertEqual(metadata["preparation"]["sources"], 3)
            self.assertEqual(metadata["train"]["paragraphs"], 5)
            self.assertEqual(metadata["validation"]["paragraphs"], 2)
            self.assertEqual(metadata["holdout"]["paragraphs"], 3)
            self.assertIn("First final paragraph.", validation_text)
            self.assertIn("Second final paragraph.", validation_text)
            self.assertNotIn("SHARED PARAGRAPH.", train_text)
            self.assertEqual(
                [source["title"] for source in metadata["sources"]],
                ["First", "Second", "Held out"],
            )
            holdout_text = (root / "combined" / "holdout.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("Held-out opening paragraph.", holdout_text)
            self.assertNotIn("Held-out opening paragraph.", train_text)
            self.assertNotIn("Held-out opening paragraph.", validation_text)


if __name__ == "__main__":
    unittest.main()

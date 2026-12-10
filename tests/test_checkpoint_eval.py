import json
import tempfile
import unittest
from pathlib import Path

from llm_project.checkpoint_eval import load_prompt_suite


class CheckpointEvaluationTests(unittest.TestCase):
    def test_loads_a_non_empty_prompt_suite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            prompts_path = Path(temporary_directory) / "prompts.json"
            prompts_path.write_text(
                json.dumps(["A character enters the room.", "What happens next?"]),
                encoding="utf-8",
            )

            self.assertEqual(
                load_prompt_suite(prompts_path),
                ["A character enters the room.", "What happens next?"],
            )

    def test_rejects_empty_or_invalid_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            prompts_path = Path(temporary_directory) / "prompts.json"
            for value in ([], ["valid", "  "], ["valid", 42]):
                with self.subTest(value=value):
                    prompts_path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "prompt"):
                        load_prompt_suite(prompts_path)


if __name__ == "__main__":
    unittest.main()

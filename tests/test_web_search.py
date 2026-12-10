import unittest

from llm_project.web_search import (
    MAX_SNIPPET_CHARS,
    normalize_results,
    search_web,
)


class WebSearchTests(unittest.TestCase):
    def test_normalize_results_discards_invalid_and_duplicate_urls(self) -> None:
        results = normalize_results(
            [
                {
                    "title": "First result",
                    "href": "https://example.com/article",
                    "body": "Evidence",
                },
                {
                    "title": "Duplicate",
                    "href": "https://example.com/article",
                    "body": "Duplicate evidence",
                },
                {
                    "title": "Unsafe scheme",
                    "href": "javascript:alert(1)",
                    "body": "Not a source",
                },
                {
                    "title": "Missing snippet",
                    "href": "https://example.com/empty",
                    "body": "",
                },
            ]
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "First result")

    def test_normalize_results_limits_snippet_length(self) -> None:
        results = normalize_results(
            [
                {
                    "title": "Long source",
                    "href": "https://example.com/long",
                    "body": "x" * (MAX_SNIPPET_CHARS + 10),
                }
            ]
        )

        self.assertEqual(len(results[0].snippet), MAX_SNIPPET_CHARS)

    def test_search_web_validates_input_before_network_access(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            search_web(" ")
        with self.assertRaisesRegex(ValueError, "between 1 and"):
            search_web("query", max_results=11)


if __name__ == "__main__":
    unittest.main()

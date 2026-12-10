"""Search public web pages and normalize results for grounded answers."""

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


MAX_RESULTS = 10
MAX_SNIPPET_CHARS = 1200


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


def normalize_results(results: list[dict[str, Any]]) -> list[SearchResult]:
    normalized = []
    seen_urls = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        title = str(result.get("title") or "").strip()
        url = str(result.get("href") or result.get("url") or "").strip()
        snippet = str(result.get("body") or result.get("snippet") or "").strip()
        parsed_url = urlsplit(url)
        if (
            not title
            or not snippet
            or parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or parsed_url.username is not None
            or parsed_url.password is not None
            or len(url) > 2048
            or url in seen_urls
        ):
            continue
        seen_urls.add(url)
        normalized.append(
            SearchResult(
                title=title[:300],
                url=url,
                snippet=snippet[:MAX_SNIPPET_CHARS],
            )
        )
    return normalized


def search_web(
    query: str,
    *,
    max_results: int = 5,
    timeout: int = 10,
) -> list[SearchResult]:
    """Run a DuckDuckGo web search; only result snippets are returned."""
    if not query.strip():
        raise ValueError("search query must not be empty")
    if not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS}")
    if timeout < 1:
        raise ValueError("timeout must be positive")

    try:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException
    except ImportError as exc:
        raise RuntimeError(
            "Web search requires the optional 'ddgs' package. "
            "Install it with: python -m pip install -r requirements-assistant.txt"
        ) from exc

    try:
        with DDGS(timeout=timeout) as search_client:
            results = search_client.text(query, max_results=max_results)
    except DDGSException as exc:
        raise RuntimeError(f"Web search failed: {exc}") from exc
    return normalize_results(results)

"""Reproducibly clean and split a local text corpus."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Any


_START_MARKER = re.compile(r"^\*\*\* START OF .* \*\*\*$", re.IGNORECASE)
_END_MARKER = re.compile(r"^\*\*\* END OF .* \*\*\*$", re.IGNORECASE)
CORPUS_FORMAT = "llm-project-clean-corpus"
CORPUS_VERSION = 1


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = output.name
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _extract_body(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    starts = [
        index for index, line in enumerate(lines) if _START_MARKER.match(line.strip())
    ]
    ends = [
        index for index, line in enumerate(lines) if _END_MARKER.match(line.strip())
    ]
    if not starts and not ends:
        return text, "none"
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError("corpus has incomplete or ambiguous start/end markers")
    return (
        "\n".join(lines[starts[0] + 1 : ends[0]]),
        "Project Gutenberg start/end markers",
    )


def clean_paragraphs(text: str) -> list[str]:
    """Normalize whitespace and keep the first instance of each paragraph."""
    normalized = unicodedata.normalize(
        "NFC",
        text.replace("\r\n", "\n").replace("\r", "\n"),
    )
    paragraphs: list[str] = []
    seen: set[str] = set()
    for raw_paragraph in re.split(r"\n\s*\n", normalized):
        paragraph = re.sub(r"\s+", " ", raw_paragraph).strip()
        if not paragraph:
            continue
        key = paragraph.casefold()
        if key in seen:
            continue
        seen.add(key)
        paragraphs.append(paragraph)
    return paragraphs


def prepare_corpus(
    raw_path: str | Path,
    output_dir: str | Path,
    *,
    source_title: str,
    source_url: str,
    license_name: str,
    license_url: str,
    validation_ratio: float = 0.1,
) -> dict[str, Any]:
    """Create ordered train/validation text files and provenance metadata."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between zero and one")
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    raw_text = raw_path.read_text(encoding="utf-8")
    body, marker_description = _extract_body(raw_text)
    paragraphs = clean_paragraphs(body)
    if len(paragraphs) < 2:
        raise ValueError("corpus must contain at least two unique paragraphs")

    validation_count = min(
        len(paragraphs) - 1,
        max(1, math.ceil(len(paragraphs) * validation_ratio)),
    )
    train_paragraphs = paragraphs[:-validation_count]
    validation_paragraphs = paragraphs[-validation_count:]
    train_text = "\n\n".join(train_paragraphs) + "\n"
    validation_text = "\n\n".join(validation_paragraphs) + "\n"

    train_path = output_dir / "train.txt"
    validation_path = output_dir / "validation.txt"
    _write_text_atomic(train_path, train_text)
    _write_text_atomic(validation_path, validation_text)

    metadata = {
        "format": CORPUS_FORMAT,
        "format_version": CORPUS_VERSION,
        "source": {
            "title": source_title,
            "url": source_url,
            "raw_filename": raw_path.name,
            "raw_sha256": _sha256_file(raw_path),
            "license": license_name,
            "license_url": license_url,
        },
        "preparation": {
            "normalization": "Unicode NFC; normalize newlines and paragraph whitespace",
            "deduplication": "exact normalized paragraphs, case-insensitive",
            "marker_handling": marker_description,
            "split": (
                "ordered paragraph split; final paragraphs reserved for validation"
            ),
            "validation_ratio": validation_ratio,
        },
        "train": {
            "filename": train_path.name,
            "sha256": _sha256_text(train_text),
            "paragraphs": len(train_paragraphs),
            "characters": len(train_text),
        },
        "validation": {
            "filename": validation_path.name,
            "sha256": _sha256_text(validation_text),
            "paragraphs": len(validation_paragraphs),
            "characters": len(validation_text),
        },
        "unique_paragraphs": len(paragraphs),
    }
    metadata_path = output_dir / "metadata.json"
    _write_text_atomic(
        metadata_path,
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_corpus", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-title", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--license-name", required=True)
    parser.add_argument("--license-url", required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()
    metadata = prepare_corpus(
        args.raw_corpus,
        args.output_dir,
        source_title=args.source_title,
        source_url=args.source_url,
        license_name=args.license_name,
        license_url=args.license_url,
        validation_ratio=args.validation_ratio,
    )
    print(
        f"Prepared {metadata['train']['paragraphs']} training and "
        f"{metadata['validation']['paragraphs']} validation paragraphs"
    )
    print(f"Metadata: {args.output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()

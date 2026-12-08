"""Train a byte-level BPE tokenizer from a local UTF-8 text file."""

import argparse
from pathlib import Path
from typing import Iterator

from llm_project.tokenizer import BytePairTokenizer


def _read_lines(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as corpus:
        yield from corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="local UTF-8 text corpus")
    parser.add_argument("--output", type=Path, required=True, help="tokenizer JSON path")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-pair-frequency", type=int, default=2)
    args = parser.parse_args()

    tokenizer = BytePairTokenizer.train(
        _read_lines(args.corpus),
        vocab_size=args.vocab_size,
        min_pair_frequency=args.min_pair_frequency,
    )
    tokenizer.save(args.output)
    print(
        f"Saved {tokenizer.vocab_size} tokens "
        f"({len(tokenizer.merges)} merges) to {args.output}"
    )


if __name__ == "__main__":
    main()

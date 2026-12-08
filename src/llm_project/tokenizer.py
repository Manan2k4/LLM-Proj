"""A small, reversible byte-level BPE tokenizer."""

import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence


_BYTE_VOCAB_SIZE = 256
_SPECIAL_TOKEN_TEXT = {"pad": "<pad>", "eos": "<eos>", "unk": "<unk>"}
_PRETOKENIZER_NAME = "unicode-word-punctuation-whitespace-v1"
_PRETOKENIZER = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)


class BytePairTokenizer:
    """Trainable byte BPE with byte fallback and reserved special-token IDs."""

    FORMAT = "llm-project-byte-bpe"
    FORMAT_VERSION = 1
    TOKENIZER_VERSION = "1.0.0"

    def __init__(
        self,
        merges: Sequence[tuple[int, int]] = (),
        target_vocab_size: int = 4096,
        min_pair_frequency: int = 2,
    ) -> None:
        if target_vocab_size < _BYTE_VOCAB_SIZE + len(_SPECIAL_TOKEN_TEXT):
            raise ValueError("target_vocab_size must fit the byte and special tokens")
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be at least 1")

        self.target_vocab_size = target_vocab_size
        self.min_pair_frequency = min_pair_frequency
        self._merges = tuple((int(left), int(right)) for left, right in merges)
        self._vocabulary = [bytes((value,)) for value in range(_BYTE_VOCAB_SIZE)]
        for merge in self._merges:
            left, right = merge
            if left < 0 or right < 0 or left >= len(self._vocabulary) or right >= len(
                self._vocabulary
            ):
                raise ValueError(f"invalid BPE merge operands: {merge}")
            self._vocabulary.append(self._vocabulary[left] + self._vocabulary[right])
        if len(self._vocabulary) + len(_SPECIAL_TOKEN_TEXT) > target_vocab_size:
            raise ValueError("merge rules exceed target_vocab_size")

        self._merge_ranks = {merge: rank for rank, merge in enumerate(self._merges)}

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_pair_frequency: int = 2,
    ) -> "BytePairTokenizer":
        """Learn frequent adjacent-byte merges from an iterable of local text."""
        if vocab_size < _BYTE_VOCAB_SIZE + len(_SPECIAL_TOKEN_TEXT):
            raise ValueError("vocab_size must be at least 259")
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be at least 1")

        sequence_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("training texts must be strings")
            for match in _PRETOKENIZER.finditer(text):
                sequence = tuple(match.group().encode("utf-8"))
                if sequence:
                    sequence_counts[sequence] += 1
        if not sequence_counts:
            raise ValueError("training corpus must contain at least one text segment")

        merge_rules: list[tuple[int, int]] = []
        while _BYTE_VOCAB_SIZE + len(merge_rules) + len(_SPECIAL_TOKEN_TEXT) < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence, frequency in sequence_counts.items():
                for pair in zip(sequence, sequence[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break

            best_pair, frequency = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if frequency < min_pair_frequency:
                break

            merge_rules.append(best_pair)
            merged_id = _BYTE_VOCAB_SIZE + len(merge_rules) - 1
            updated_counts: Counter[tuple[int, ...]] = Counter()
            for sequence, sequence_frequency in sequence_counts.items():
                merged_sequence: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == best_pair[0]
                        and sequence[index + 1] == best_pair[1]
                    ):
                        merged_sequence.append(merged_id)
                        index += 2
                    else:
                        merged_sequence.append(sequence[index])
                        index += 1
                updated_counts[tuple(merged_sequence)] += sequence_frequency
            sequence_counts = updated_counts

        return cls(
            merges=merge_rules,
            target_vocab_size=vocab_size,
            min_pair_frequency=min_pair_frequency,
        )

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return self._merges

    @property
    def vocab_size(self) -> int:
        return len(self._vocabulary) + len(_SPECIAL_TOKEN_TEXT)

    @property
    def pad_id(self) -> int:
        return len(self._vocabulary)

    @property
    def eos_id(self) -> int:
        return len(self._vocabulary) + 1

    @property
    def unk_id(self) -> int:
        return len(self._vocabulary) + 2

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        """Encode UTF-8 text; byte fallback means ordinary text has no OOVs."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        token_ids: list[int] = []
        for match in _PRETOKENIZER.finditer(text):
            symbols = list(match.group().encode("utf-8"))
            while len(symbols) > 1:
                ranked_pairs = (
                    (self._merge_ranks[pair], pair)
                    for pair in zip(symbols, symbols[1:])
                    if pair in self._merge_ranks
                )
                best = min(ranked_pairs, default=None)
                if best is None:
                    break
                _, best_pair = best

                merged_symbols: list[int] = []
                index = 0
                while index < len(symbols):
                    if (
                        index + 1 < len(symbols)
                        and symbols[index] == best_pair[0]
                        and symbols[index + 1] == best_pair[1]
                    ):
                        merged_symbols.append(
                            _BYTE_VOCAB_SIZE + self._merge_ranks[best_pair]
                        )
                        index += 2
                    else:
                        merged_symbols.append(symbols[index])
                        index += 1
                symbols = merged_symbols
            token_ids.extend(symbols)

        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs, optionally omitting PAD, EOS, and UNK markers."""
        special_text = {
            self.pad_id: _SPECIAL_TOKEN_TEXT["pad"],
            self.eos_id: _SPECIAL_TOKEN_TEXT["eos"],
            self.unk_id: _SPECIAL_TOKEN_TEXT["unk"],
        }
        parts: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes() -> None:
            if byte_buffer:
                parts.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in token_ids:
            if not isinstance(token_id, int) or not 0 <= token_id < self.vocab_size:
                raise ValueError(f"token ID is outside this vocabulary: {token_id!r}")
            if token_id < len(self._vocabulary):
                byte_buffer.extend(self._vocabulary[token_id])
                continue
            if not skip_special_tokens:
                flush_bytes()
                parts.append(special_text[token_id])

        flush_bytes()
        return "".join(parts)

    def pad(self, token_ids: Sequence[int], length: int) -> list[int]:
        """Right-pad a token sequence; reject truncation rather than losing data."""
        if length < 0:
            raise ValueError("length must be non-negative")
        if len(token_ids) > length:
            raise ValueError("length is shorter than the token sequence")
        return list(token_ids) + [self.pad_id] * (length - len(token_ids))

    def save(self, path: str | Path) -> None:
        """Write vocabulary and merge rules atomically as a versioned JSON file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.FORMAT,
            "format_version": self.FORMAT_VERSION,
            "tokenizer_version": self.TOKENIZER_VERSION,
            "config": {
                "target_vocab_size": self.target_vocab_size,
                "min_pair_frequency": self.min_pair_frequency,
                "pretokenizer": _PRETOKENIZER_NAME,
                "encoding": "utf-8",
                "byte_fallback": True,
            },
            "vocabulary_hex": [token.hex() for token in self._vocabulary],
            "merges": [list(merge) for merge in self._merges],
            "special_tokens": {
                name: {"text": text, "id": token_id}
                for (name, text), token_id in zip(
                    _SPECIAL_TOKEN_TEXT.items(),
                    (self.pad_id, self.eos_id, self.unk_id),
                )
            },
        }

        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = output.name
                json.dump(payload, output, ensure_ascii=True, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    @classmethod
    def load(cls, path: str | Path) -> "BytePairTokenizer":
        """Load a tokenizer artifact and verify its serialized vocabulary."""
        with Path(path).open("r", encoding="utf-8") as source:
            payload = json.load(source)
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unrecognized tokenizer artifact format")
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported tokenizer artifact format version")
        if payload.get("tokenizer_version") != cls.TOKENIZER_VERSION:
            raise ValueError("unsupported tokenizer version")

        config = payload.get("config")
        if not isinstance(config, dict) or (
            config.get("pretokenizer") != _PRETOKENIZER_NAME
            or config.get("encoding") != "utf-8"
            or config.get("byte_fallback") is not True
        ):
            raise ValueError("tokenizer artifact has incompatible configuration")

        raw_merges = payload.get("merges")
        if not isinstance(raw_merges, list) or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(value, int) for value in pair)
            for pair in raw_merges
        ):
            raise ValueError("tokenizer artifact has invalid merge rules")

        tokenizer = cls(
            merges=[(pair[0], pair[1]) for pair in raw_merges],
            target_vocab_size=config.get("target_vocab_size"),
            min_pair_frequency=config.get("min_pair_frequency"),
        )
        if payload.get("vocabulary_hex") != [
            token.hex() for token in tokenizer._vocabulary
        ]:
            raise ValueError("tokenizer vocabulary does not match its merge rules")
        expected_special_tokens = {
            name: {"text": text, "id": token_id}
            for (name, text), token_id in zip(
                _SPECIAL_TOKEN_TEXT.items(),
                (tokenizer.pad_id, tokenizer.eos_id, tokenizer.unk_id),
            )
        }
        if payload.get("special_tokens") != expected_special_tokens:
            raise ValueError("tokenizer special-token metadata is inconsistent")
        return tokenizer

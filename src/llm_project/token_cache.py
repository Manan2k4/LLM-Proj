"""Create and validate local token-ID caches for a prepared corpus."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from llm_project.corpus import CORPUS_FORMAT, CORPUS_VERSION
from llm_project.offline import MANIFEST_FORMAT, MANIFEST_VERSION
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import sha256_file


TOKEN_CACHE_FORMAT = "llm-project-token-cache"
TOKEN_CACHE_VERSION = 1


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = output.name
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def create_token_caches(
    dataset_dir: str | Path,
    tokenizer_path: str | Path,
    cache_dir: str | Path,
) -> dict[str, Path]:
    dataset_dir = Path(dataset_dir)
    tokenizer_path = Path(tokenizer_path)
    cache_dir = Path(cache_dir)
    metadata_path = dataset_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("format") != CORPUS_FORMAT
        or metadata.get("format_version") != CORPUS_VERSION
    ):
        raise ValueError("unrecognized prepared corpus metadata")

    tokenizer = BytePairTokenizer.load(tokenizer_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    cache_paths: dict[str, Path] = {}
    splits = ["train", "validation"]
    if "holdout" in metadata:
        splits.append("holdout")
    for split in splits:
        split_metadata = metadata[split]
        text_path = dataset_dir / split_metadata["filename"]
        text_hash = sha256_file(text_path)
        if text_hash != split_metadata["sha256"]:
            raise ValueError(f"{split} text does not match its corpus metadata")
        text = text_path.read_text(encoding="utf-8")
        token_ids = torch.tensor(
            tokenizer.encode(text, add_eos=True),
            dtype=torch.long,
        )
        if token_ids.numel() < 2:
            raise ValueError(f"{split} text produces too few tokens")
        cache_path = cache_dir / f"{split}_tokens.pt"
        _atomic_torch_save(
            {
                "format": TOKEN_CACHE_FORMAT,
                "format_version": TOKEN_CACHE_VERSION,
                "split": split,
                "text_sha256": text_hash,
                "tokenizer_sha256": tokenizer_hash,
                "token_ids": token_ids,
            },
            cache_path,
        )
        cache_paths[split] = cache_path
    return cache_paths


def load_token_cache(
    cache_path: str | Path,
    text_path: str | Path,
    tokenizer_path: str | Path,
    split: str,
) -> torch.Tensor:
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != TOKEN_CACHE_FORMAT
        or payload.get("format_version") != TOKEN_CACHE_VERSION
        or payload.get("split") != split
    ):
        raise ValueError(f"invalid {split} token cache format")
    if payload.get("text_sha256") != sha256_file(text_path):
        raise ValueError(f"{split} token cache does not match its text file")
    if payload.get("tokenizer_sha256") != sha256_file(tokenizer_path):
        raise ValueError(f"{split} token cache does not match its tokenizer")
    token_ids = payload.get("token_ids")
    if (
        not isinstance(token_ids, torch.Tensor)
        or token_ids.dtype != torch.long
        or token_ids.ndim != 1
        or token_ids.numel() < 2
    ):
        raise ValueError(f"{split} token cache contains invalid token IDs")
    return token_ids


def write_offline_manifest(
    manifest_path: str | Path,
    resource_paths: dict[str, str | Path],
) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    resources = []
    for name, resource_path in resource_paths.items():
        path = Path(resource_path).resolve()
        resources.append(
            {
                "name": name,
                "path": os.path.relpath(path, manifest_path.parent.resolve()),
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "format": MANIFEST_FORMAT,
        "format_version": MANIFEST_VERSION,
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("torch", "numpy")
        },
        "resources": resources,
    }
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = output.name
            json.dump(manifest, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--raw-corpus", type=Path, action="append")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--evaluation-prompts", type=Path)
    parser.add_argument("--heldout-prompts", type=Path)
    args = parser.parse_args()
    if (args.manifest is None) != (args.raw_corpus is None):
        parser.error("--manifest and --raw-corpus must be provided together")

    caches = create_token_caches(
        args.dataset_dir,
        args.tokenizer,
        args.cache_dir,
    )
    for split, cache_path in caches.items():
        print(f"Saved {split} token cache: {cache_path}")

    if args.manifest is not None and args.raw_corpus is not None:
        metadata_path = args.dataset_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        sources = metadata.get("sources", [metadata["source"]])
        if len(sources) != len(args.raw_corpus):
            parser.error(
                "the number of --raw-corpus paths must match corpus metadata sources"
            )
        resources = {
            f"raw corpus: {source['title']}": raw_path
            for source, raw_path in zip(sources, args.raw_corpus)
        }
        resources.update(
            {
                "prepared corpus metadata": metadata_path,
                "training text": args.dataset_dir / metadata["train"]["filename"],
                "validation text": (
                    args.dataset_dir / metadata["validation"]["filename"]
                ),
                "tokenizer": args.tokenizer,
                "training token cache": caches["train"],
                "validation token cache": caches["validation"],
            }
        )
        if "holdout" in metadata:
            resources["held-out text"] = (
                args.dataset_dir / metadata["holdout"]["filename"]
            )
            resources["held-out token cache"] = caches["holdout"]
        if args.source_manifest is not None:
            resources["corpus source manifest"] = args.source_manifest
        if args.evaluation_prompts is not None:
            resources["evaluation prompt suite"] = args.evaluation_prompts
        if args.heldout_prompts is not None:
            resources["held-out prompt suite"] = args.heldout_prompts
        write_offline_manifest(
            args.manifest,
            resources,
        )
        print(f"Saved offline manifest: {args.manifest}")


if __name__ == "__main__":
    main()

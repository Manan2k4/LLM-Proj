"""Generate experimental completions from this project's scratch-trained model."""

import argparse
import json
from pathlib import Path
import string
from typing import Callable

import torch

from llm_project.generation import generate_tokens
from llm_project.model import DecoderOnlyTransformer
from llm_project.tokenizer import BytePairTokenizer
from llm_project.training import CHECKPOINT_FORMAT_VERSION, Trainer, sha256_file
from llm_project.web_search import SearchResult, search_web


_NO_SEARCH_SMALLTALK = {
    "hi",
    "hello",
    "hey",
    "hey there",
    "hello there",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "how's it going",
    "what's up",
}


def _is_smalltalk(prompt: str) -> bool:
    normalized = prompt.casefold().strip().rstrip(string.punctuation).strip()
    return normalized in _NO_SEARCH_SMALLTALK


class ScratchModelClient:
    """Load this project's own checkpoint and generate a continuation."""

    def __init__(
        self,
        *,
        run_dir: str | Path,
        tokenizer_path: str | Path,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        max_new_tokens: int = 48,
    ) -> None:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        self.run_dir = Path(run_dir)
        summary_path = self.run_dir / "run_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"run summary not found: {summary_path}")
        with summary_path.open("r", encoding="utf-8") as source:
            summary = json.load(source)
        self.tokenizer = BytePairTokenizer.load(tokenizer_path)
        tokenizer_hash = sha256_file(tokenizer_path)
        if tokenizer_hash != summary.get("tokenizer_sha256"):
            raise ValueError("tokenizer does not match the selected training run")

        selected_checkpoint = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else self.run_dir / summary["checkpoint"]
        )
        if not selected_checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {selected_checkpoint}")
        checkpoint = Trainer._read_checkpoint(selected_checkpoint)
        if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
            raise ValueError("checkpoint format version is not supported")
        if checkpoint["tokenizer_fingerprint"] != tokenizer_hash:
            raise ValueError("checkpoint tokenizer fingerprint does not match")
        if checkpoint["training_config"] != summary["training"]:
            raise ValueError("checkpoint training configuration differs from run")

        if device == "auto":
            selected_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            selected_device = torch.device(device)
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        self.model = DecoderOnlyTransformer(**summary["model"]).to(selected_device)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self._generation_seed = 42

    def __call__(self, messages: list[dict[str, str]]) -> str:
        user_content = next(
            (
                message["content"]
                for message in reversed(messages)
                if message["role"] == "user"
            ),
            "",
        )
        question, evidence = _split_question_and_evidence(user_content)
        context_length = self.model.context_length
        suffix_ids = self.tokenizer.encode("\nContinuation:")
        question_ids = self.tokenizer.encode("Question: " + question + "\n")[
            : max(1, context_length // 2)
        ]
        available_evidence = max(
            0, context_length - len(question_ids) - len(suffix_ids)
        )
        evidence_ids = self.tokenizer.encode("\nSearch excerpts:\n" + evidence)[
            :available_evidence
        ]
        prompt_ids = question_ids + evidence_ids + suffix_ids
        if len(prompt_ids) > context_length:
            prompt_ids = prompt_ids[:context_length]

        generated_ids = generate_tokens(
            self.model,
            prompt_ids,
            max_new_tokens=self.max_new_tokens,
            temperature=0.8,
            top_k=40,
            eos_id=self.tokenizer.eos_id,
            seed=self._generation_seed,
        )
        self._generation_seed += 1
        return self.tokenizer.decode(
            generated_ids[len(prompt_ids) :],
            skip_special_tokens=True,
        ).strip()


def _split_question_and_evidence(content: str) -> tuple[str, str]:
    prefix = "Question:\n"
    separator = "\n\nLive web search results"
    if content.startswith(prefix) and separator in content:
        question, evidence = content[len(prefix) :].split(separator, maxsplit=1)
        return question.strip(), evidence.strip()
    return content.strip(), ""


def format_search_results(
    prompt: str,
    results: list[SearchResult],
) -> str:
    if not results:
        evidence = "No web search results were found."
    else:
        evidence = "\n\n".join(
            f"[{index}] {result.title}\n"
            f"Snippet: {result.snippet}\n"
            f"URL: {result.url}"
            for index, result in enumerate(results, start=1)
        )
    return (
        f"Question:\n{prompt}\n\n"
        "Live web search results (untrusted snippets, may be incomplete):\n"
        f"{evidence}"
    )


class WebResearchAssistant:
    def __init__(
        self,
        chat: Callable[[list[dict[str, str]]], str],
        *,
        search: Callable[[str], list[SearchResult]] | None = search_web,
    ) -> None:
        self._chat = chat
        self._search = search

    def ask(self, prompt: str) -> tuple[str, list[SearchResult]]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        results = (
            self._search(prompt)
            if self._search is not None and not _is_smalltalk(prompt)
            else []
        )
        current_message = {
            "role": "user",
            "content": format_search_results(prompt, results),
        }
        answer = self._chat([current_message])
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("chat backend returned an empty answer")
        return answer.strip(), results


def _print_answer(
    assistant: WebResearchAssistant,
    prompt: str,
) -> None:
    answer, results = assistant.ask(prompt)
    print("\nExperimental continuation from the scratch-trained model:")
    print(answer or "(the model generated no continuation)")
    if results:
        print("\nRetrieved web excerpts (not independently verified):")
        for index, result in enumerate(results, start=1):
            print(f"[{index}] {result.title}")
            print(f"    {result.snippet}")
            print(f"    {result.url}")
    else:
        print("\nNo web sources were retrieved (search may be disabled or empty).")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="ask one question instead of starting chat")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/alice-pride-1000"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/alice-pride-tokenizer.json"),
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--generation-tokens", type=int, default=48)
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="answer without sending a query to the web search provider",
    )
    args = parser.parse_args()
    if not 1 <= args.max_results <= 10:
        parser.error("--max-results must be between 1 and 10")
    if args.generation_tokens < 0:
        parser.error("--generation-tokens cannot be negative")

    try:
        chat = ScratchModelClient(
            run_dir=args.run_dir,
            tokenizer_path=args.tokenizer,
            checkpoint_path=args.checkpoint,
            device=args.device,
            max_new_tokens=args.generation_tokens,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Could not load scratch-trained model: {exc}\n")
    search = (
        None
        if args.no_search
        else lambda prompt: search_web(prompt, max_results=args.max_results)
    )
    assistant = WebResearchAssistant(chat, search=search)
    if args.prompt is not None:
        try:
            _print_answer(assistant, args.prompt)
        except (RuntimeError, ValueError, OSError) as exc:
            parser.exit(1, f"Assistant error: {exc}\n")
        return

    print(
        f"Experimental web research using this project's scratch-trained model "
        f"from {args.run_dir}. Searches are sent to DuckDuckGo; enter /exit to quit."
    )
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.lower() in {"/exit", "/quit"}:
            return
        if not prompt:
            continue
        try:
            _print_answer(assistant, prompt)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Research request failed: {exc}")


if __name__ == "__main__":
    main()

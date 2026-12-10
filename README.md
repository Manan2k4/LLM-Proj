# Small language-model experiments

This project is being built in milestones. Milestone 2 added a small, randomly
initialized MLP that predicts each token's immediate successor. It is a
next-token training baseline, not a Transformer: each prediction sees only the
current token, with no attention or longer context.

Milestone 3 adds a custom byte-level BPE tokenizer. Byte fallback keeps any
UTF-8 text representable, while the saved JSON artifact records its vocabulary,
merge rules, configuration, and special-token IDs. The trainer uses a
deterministic Unicode word/punctuation/whitespace pre-tokenizer; BPE merges do
not cross those segment boundaries.

Milestone 4 adds a configurable decoder-only Transformer with learned position
embeddings, causal multi-head self-attention, residual feed-forward blocks, and
an optional tied language-model head.

Milestone 5 adds an offline trainer for in-memory token streams. It uses
optimizer-step-based gradient accumulation, AdamW, warmup/cosine learning-rate
scheduling, gradient clipping, validation loss, and flushed JSONL metrics.
Full checkpoints include model/optimizer/scheduler/scaler state, data and
tokenizer fingerprints, progress counters, and random-number-generator state.
Checkpoint writes are atomic, fresh runs cannot overwrite a non-empty run
directory, and recovery falls back past unreadable checkpoint files. Automatic
device selection uses CUDA when available and otherwise CPU. FP32 is the
default; FP16 is optional on CUDA. In automatic mode, a CUDA out-of-memory
error before an optimizer update retries that update on CPU in FP32. An error
during the optimizer update is surfaced instead of risking a partial update.
The trainer seed controls data sampling and training RNG state; call
`torch.manual_seed(config.seed)` before constructing the model to reproduce its
initial weights.

The neural-network implementations use PyTorch for model layers, cross-entropy,
automatic differentiation, and AdamW updates. The tokenizer uses only the
Python standard library.

## Run the tests (PowerShell)

```powershell
$python = Join-Path $env:LOCALAPPDATA 'LLMProject\milestone1-venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $python -m unittest discover -s tests -v
```

## Train a tokenizer from a local UTF-8 corpus (PowerShell)

```powershell
$python = Join-Path $env:LOCALAPPDATA 'LLMProject\milestone1-venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $python -m llm_project.train_tokenizer 'C:\path\to\corpus.txt' `
    --output 'C:\path\to\tokenizer.json' --vocab-size 4096
```

The output vocabulary size includes 256 byte tokens and the `<pad>`, `<eos>`,
and `<unk>` special tokens. If the corpus has too few frequent pairs, training
stops below the requested maximum. Ordinary text uses byte fallback, so `<unk>`
is reserved for explicit unknown markers rather than out-of-vocabulary text.

The trainer accepts local token-ID streams directly. To start a new run, create
a `DecoderOnlyTransformer` with the tokenizer's `vocab_size`, then pass the
training and validation token tensors, a SHA-256 fingerprint of the tokenizer
artifact (using `sha256_file`), a `TrainingConfig`, and a new run directory to
`Trainer`. Checkpoints and `metrics.jsonl` are written inside that directory.

## Milestones 6–8: offline experiment workflow

The trainer now treats Ctrl+C, a stop-file, and a per-invocation duration limit
as graceful stop requests. It completes the current optimizer update, flushes
metrics, and checkpoints before returning. `inspect_run` prints recent metrics
and checkpoint names. The offline readiness checker makes no network requests;
it verifies the resources and exact PyTorch/NumPy versions listed in its
manifest. It verifies the active environment but does not vendor package
installers or the NVIDIA driver.

The initial smoke experiment used Project Gutenberg eBook #11, *Alice's
Adventures in Wonderland*. The extended experiment adds eBook #1342, *Pride
and Prejudice*, to increase the small corpus and vary its prose. Copyright
status can vary by jurisdiction; users outside the United States should check
local law. The source manifest records those works and a third, entirely
held-out work, *The Strange Case of Dr Jekyll and Mr Hyde* (eBook #43).

Prepare a per-source, ordered train/validation split, train the tokenizer from
combined training text only, cache token IDs, and create the offline manifest:

```powershell
& $python -m llm_project.corpus `
    --source-manifest 'data\corpus_sources.json' `
    --output-dir 'data\combined' --validation-ratio 0.1
& $python -m llm_project.train_tokenizer 'data\combined\train.txt' `
    --output 'artifacts\alice-pride-tokenizer.json' --vocab-size 1024
& $python -m llm_project.token_cache `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --manifest 'data\combined_offline_manifest.json' `
    --raw-corpus 'data\raw\pg11_alice_in_wonderland.txt' `
    --raw-corpus 'data\raw\pg1342_pride_and_prejudice.txt' `
    --raw-corpus 'data\raw\pg43_dr_jekyll_and_mr_hyde.txt' `
    --source-manifest 'data\corpus_sources.json' `
    --evaluation-prompts 'data\evaluation_prompts.json' `
    --heldout-prompts 'data\heldout_prompts.json'
& $python -m llm_project.offline 'data\combined_offline_manifest.json'
```

Train from the local caches, evaluate validation loss, and save a short sample:

```powershell
& $python -m llm_project.experiment `
    --dataset-dir 'data\processed' `
    --tokenizer 'artifacts\alice_tokenizer.json' `
    --cache-dir 'data\processed\token_cache' `
    --run-dir 'runs\alice-baseline' `
    --vocab-size 512 --steps 100 --batch-size 2 --sequence-length 128 `
    --gradient-accumulation-steps 2 --warmup-steps 5 `
    --eval-interval 20 --eval-batches 2 --checkpoint-interval 50 `
    --device cuda --precision fp32
& $python -m llm_project.inspect_run 'runs\alice-baseline' --tail 10
```

Add `--max-session-seconds 1800` for a time limit. For a stop-file, pass
`--stop-file runs\alice-baseline\STOP` and create that file from another
PowerShell window while training. Ctrl+C has the same
optimizer-boundary behavior. To evaluate and sample from an existing checkpoint
without continuing training:

```powershell
& $python -m llm_project.checkpoint_eval `
    --run-dir 'runs\alice-baseline' `
    --dataset-dir 'data\processed' `
    --tokenizer 'artifacts\alice_tokenizer.json' `
    --cache-dir 'data\processed\token_cache'
```

Milestone 7's 100-step run used a 512-token tokenizer and an 875,264-parameter
4-layer, width-128 Transformer. Validation loss went from 6.301 before
training to 4.295 after training; the final-step metrics recorded 14,579
tokens/second and 51,200 tokens seen. An 80-token sample was still visibly
garbled, so this is a pipeline smoke experiment, not evidence of useful or
general language capability.

## Extended training and held-out evaluation

The run prepared the two training books independently, reserving each book's
final 10% of paragraphs for validation and removing exact case-insensitive
duplicates across sources. The resulting training split has 2,822 paragraphs
and in-domain validation has 314. A 1,024-token tokenizer was fit only to the
training split. *Dr Jekyll and Mr Hyde* was held out in full and was excluded
from both model training and tokenizer fitting; its token stream contains
74,744 tokens. The source list, hashes, tokenizer, caches, and prompt suites are
recorded in `data\combined_offline_manifest.json`.

The fresh-from-initialization run at `runs\alice-pride-1000` used the same
4-layer, width-128 architecture, 1,000 optimizer steps, FP32 on the GTX 1650,
and 512,000 training tokens. Its 8-batch validation loss fell from 6.969
before training to 3.406 at step 1,000. A separate 8-batch final evaluation
was 3.457, and an independent 16-batch checkpoint evaluation was 3.482;
evaluation uses sampled windows, so the exact estimate varies. Four fixed
prompts are saved in `data\evaluation_prompts.json`; generated continuations
remain mostly incoherent. The longer run improves next-token fit on these two
books, but still does not make a useful conversational assistant. Keep this
distinction in mind when interpreting the loss numbers.

Two independent 1,000-step runs (seeds 42 and 123) were evaluated over every
next-token target in the held-out book. Mean cross-entropy fell from 6.954 at
random initialization to 3.651 after training (mean perplexity 1,048 to 38.5).
The seed-specific losses were 3.658 and 3.644. This demonstrates next-token
generalization to one unseen book, not broad language competence: generations
from the held-out prompt suite are still mostly incoherent.

The held-out evaluation is deliberately separate from the trainer's
validation metric. It loads the checkpoint weights without changing or
weakening resume-time dataset-fingerprint checks.

To reproduce the prompt-suite evaluation:

```powershell
& $python -m llm_project.checkpoint_eval `
    --run-dir 'runs\alice-pride-1000' `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --prompts-file 'data\evaluation_prompts.json' `
    --eval-batches 16 --generation-tokens 64
```

Evaluate the complete held-out book and generate from prompts not drawn from
the training books:

```powershell
& $python -m llm_project.heldout_eval `
    --run-dir 'runs\alice-pride-1000' `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' --device cuda
& $python -m llm_project.checkpoint_eval `
    --run-dir 'runs\alice-pride-1000' `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --prompts-file 'data\heldout_prompts.json' `
    --output 'runs\alice-pride-1000\heldout_generation.json' `
    --eval-batches 16 --generation-tokens 64
```

`runs\alice-pride-1000\heldout_evaluation.json` and
`runs\alice-pride-seed-123\heldout_evaluation.json` contain both seed results.
The prompt samples are in
`runs\alice-pride-1000\heldout_generation.json`.

Milestone 8 compares the baseline against a 6-layer, width-192 model on the
same GTX 1650 with FP32, batch size 2, sequence length 128, two warm-up
updates, and five measured updates. The measured median was about 14,828
tokens/second for the baseline and 9,161 for the larger model. Peak allocated
CUDA memory was about 36.9 MiB versus 83.2 MiB. The larger model was about
0.62x as fast and used about 2.26x peak allocated memory in this short run;
these measurements do not justify scaling up. Both the training metrics and
benchmark output are saved as JSON/JSONL under `runs`.

To reproduce the extended experiment from random initialization on the
combined corpus, rather than resuming the 100-step single-book run:

```powershell
& $python -m llm_project.experiment `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --run-dir 'runs\alice-pride-1000' `
    --vocab-size 1024 --steps 1000 --batch-size 2 --sequence-length 128 `
    --gradient-accumulation-steps 2 --learning-rate 0.0003 `
    --warmup-steps 20 --eval-interval 100 --eval-batches 8 `
    --checkpoint-interval 100 --max-checkpoints 11 `
    --device cuda --precision fp32 --max-session-seconds 600
& $python -m llm_project.checkpoint_eval `
    --run-dir 'runs\alice-pride-1000' `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --prompts-file 'data\evaluation_prompts.json' `
    --eval-batches 16 --generation-tokens 80
```

To repeat the independent seed run:

```powershell
& $python -m llm_project.experiment `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' `
    --run-dir 'runs\alice-pride-seed-123' `
    --vocab-size 1024 --steps 1000 --batch-size 2 --sequence-length 128 `
    --gradient-accumulation-steps 2 --learning-rate 0.0003 `
    --warmup-steps 20 --eval-interval 100 --eval-batches 8 `
    --checkpoint-interval 500 --max-checkpoints 3 `
    --device cuda --precision fp32 --seed 123 --max-session-seconds 600
& $python -m llm_project.heldout_eval `
    --run-dir 'runs\alice-pride-seed-123' `
    --dataset-dir 'data\combined' `
    --tokenizer 'artifacts\alice-pride-tokenizer.json' `
    --cache-dir 'data\combined\token_cache' --device cuda
```

To repeat the scaling measurement in a fresh output directory:

```powershell
& $python -m llm_project.benchmark_scaling `
    --dataset-dir 'data\processed' `
    --tokenizer 'artifacts\alice_tokenizer.json' `
    --cache-dir 'data\processed\token_cache' `
    --output-dir 'runs\scaling-next' `
    --warmup-steps 2 --measured-steps 5 `
    --batch-size 2 --sequence-length 128 `
    --gradient-accumulation-steps 1 --device cuda --precision fp32
```

## Scratch-trained model with web retrieval

The web-research command uses the project's own randomly initialized and
trained Transformer checkpoint. It does not use Ollama or pretrained model
weights. The default experiment is the 940,800-parameter,
1,000-step checkpoint trained on two Project Gutenberg novels. It was designed
to learn next-token continuation, not follow instructions or answer questions;
its generated continuation is often incoherent. Search does not turn this
checkpoint into a capable assistant.

Install the optional DuckDuckGo search dependency and start the experiment from
the repository root:

```powershell
$python = Join-Path $env:LOCALAPPDATA 'LLMProject\milestone1-venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $python -m ensurepip --upgrade
& $python -m pip install -r requirements-assistant.txt
& $python -m llm_project.assistant
```

Ask one question, or disable network search to test only the local checkpoint:

```powershell
& $python -m llm_project.assistant `
    --prompt 'What are the latest developments in battery recycling?'
& $python -m llm_project.assistant --no-search --prompt 'Hello'
```

The command skips web search for a small set of exact greeting/small-talk
phrases; other prompts retrieve DuckDuckGo snippets and supply a bounded
portion alongside the question to the scratch-trained model. It prints the
generated continuation separately from retrieved excerpts and source URLs. The
checkpoint has not learned citation formatting, evidence evaluation, or
instruction following, so excerpts are not verified answers and the model may
ignore them. Treat this as an end-to-end retrieval/inference experiment, not a
reliable research assistant.

By default, the command loads
`runs\alice-pride-1000\checkpoint_step_00001000.pt` and verifies it against
`artifacts\alice-pride-tokenizer.json`. Use `--run-dir`, `--tokenizer`, and
`--checkpoint` to select a different compatible from-scratch run. `--device`
accepts `auto`, `cpu`, or `cuda`; `--generation-tokens` limits the completion.
The search provider receives the query text. Model inference and checkpoint
loading stay local. No pretrained model download or Ollama server is required.

To make this model genuinely useful for tool selection, evidence synthesis,
and supported answers, substantial further work remains: collect legally
usable and diverse training data; improve the base model and tokenizer within
measured hardware limits; create an instruction/tool-use fine-tuning dataset;
train and evaluate those behaviors; then build evidence verification and
citation checks with held-out tasks. The current two-book experiment is far
below that capability threshold.

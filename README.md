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

The sample experiment uses Project Gutenberg eBook #11, *Alice's Adventures in
Wonderland*. Copyright status can vary by jurisdiction; users outside the
United States should check local law. The local provenance file retains the
source and Project Gutenberg license links.

Prepare the cleaned, ordered train/validation split, train the tokenizer from
training text only, cache token IDs, and create the offline manifest:

```powershell
& $python -m llm_project.corpus 'data\raw\pg11_alice_in_wonderland.txt' `
    --output-dir 'data\processed' `
    --source-title "Alice's Adventures in Wonderland by Lewis Carroll" `
    --source-url 'https://www.gutenberg.org/files/11/11-0.txt' `
    --license-name 'Project Gutenberg License; users outside the United States should verify local copyright status' `
    --license-url 'https://www.gutenberg.org/policy/license.html' `
    --validation-ratio 0.1
& $python -m llm_project.train_tokenizer 'data\processed\train.txt' `
    --output 'artifacts\alice_tokenizer.json' --vocab-size 512
& $python -m llm_project.token_cache `
    --dataset-dir 'data\processed' `
    --tokenizer 'artifacts\alice_tokenizer.json' `
    --cache-dir 'data\processed\token_cache' `
    --manifest 'data\offline_manifest.json' `
    --raw-corpus 'data\raw\pg11_alice_in_wonderland.txt'
& $python -m llm_project.offline 'data\offline_manifest.json'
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

Milestone 8 compares the baseline against a 6-layer, width-192 model on the
same GTX 1650 with FP32, batch size 2, sequence length 128, two warm-up
updates, and five measured updates. The measured median was about 14,828
tokens/second for the baseline and 9,161 for the larger model. Peak allocated
CUDA memory was about 36.9 MiB versus 83.2 MiB. The larger model was about
0.62x as fast and used about 2.26x peak allocated memory in this short run;
these measurements do not justify scaling up. Both the training metrics and
benchmark output are saved as JSON/JSONL under `runs`.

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

# Small Language Model from Scratch

[![CI](https://github.com/tanishq-2004/SLM-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/tanishq-2004/SLM-from-scratch/actions/workflows/tests.yml) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tanishq-2004/SLM-from-scratch/blob/main/notebooks/colab_training.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A decoder-only GPT-style Transformer implemented directly in PyTorch: custom causal
multi-head self-attention, pre-LayerNorm residual blocks, GELU feed-forward layers,
learned or sinusoidal positions, tied token embeddings, and autoregressive KV-cache
decoding. The tokenizer is byte-level BPE using the Hugging Face `tokenizers` library;
the language model itself does not use a pretrained model or `nn.Transformer`.

This is a clean engineering continuation of
[the original repository](https://github.com/tanishq-2004/transformer-from-scratch).
The original repository is preserved unchanged.

## What is included

- Training pipeline with AdamW, warmup/cosine learning-rate schedule, gradient clipping,
  mixed precision selected for the available CUDA device, and atomic checkpoints.
- Checkpoints preserve Python, NumPy, CPU Torch, and CUDA RNG states for resumable runs.
- Deterministic token-weighted held-out perplexity evaluator.
- KV-cache vs no-cache greedy decoding benchmark with warmups, synchronization, and
  repeated measurements.
- Input/config validation, unit tests for causal masking and cache equivalence, and CI.
- CPU smoke-test configuration using Tiny Shakespeare; full configuration uses TinyStories.

## Quick start

Python 3.10+ is recommended. For a hosted GPU workflow that saves checkpoints to Google Drive, open the [Colab training notebook](notebooks/colab_training.ipynb).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m pytest
python -m src.train --config configs/smoke.yaml
```

The smoke run downloads Tiny Shakespeare, trains a small model, and writes checkpoints
under `checkpoints/`. The first run requires an internet connection. Training outputs,
datasets, tokenizers, and checkpoints are intentionally excluded from Git.

## Full TinyStories training

```bash
python -m src.train --config configs/small.yaml
```

The default full run uses 200,000 TinyStories training examples, 8,000 steps, an 8,000
token vocabulary, and a 6-layer / 6-head / 384-dimensional model. GPU memory and run time
depend on the hardware. Start with the smoke config before allocating GPU time.

Resume from a checkpoint:

```bash
python -m src.train --config configs/small.yaml --resume checkpoints/ckpt_step_4000.pt
```

Use the same dataset, tokenizer, model architecture, seed, and training settings
when resuming. Checkpoints include hashes of the tokenizer and encoded train/validation
streams plus a configuration fingerprint; a mismatch is rejected before training
continues. Python, NumPy, CPU Torch, CUDA, optimizer, and AMP-scaler states are restored.
The device, GPU model, precision mode, and PyTorch version are checked on resume.
The requested `max_steps` may be extended. When it changes, the learning-rate schedule
is recalculated against the new total; keep the original `max_steps` to preserve the
same schedule. Bitwise reproducibility still depends on matching software, hardware,
and deterministic-kernel behavior.

## Evaluate and benchmark

```bash
python build_train_hashes.py
python -m src.evaluate --config configs/small.yaml \\
  --checkpoint checkpoints/ckpt_step_8000.pt --split test --dedupe \\
  --output logs/test_corpus_eval.json

python -m src.benchmark --config configs/small.yaml \\
  --checkpoint checkpoints/ckpt_step_8000.pt --new_tokens 100 \\
  --warmup 2 --repeats 5 --output logs/kv_benchmark.json
```

Generate text from the trained checkpoint:

```bash
python -m src.generate --config configs/small.yaml \
  --checkpoint checkpoints/ckpt_step_8000.pt \
  --prompt "Once upon a time" --max_new_tokens 80 \
  --temperature 0.8 --top_k 50 --seed 42
```

Set `--temperature 0` for greedy decoding, `--top_k 0` to disable top-k,
and pass `--top_p 0.9` to enable nucleus sampling. The command validates
the checkpoint architecture and tokenizer vocabulary against the config.

The corpus evaluator scores every next-token target once, in non-overlapping chunks of
the configured context length. This is a deterministic corpus metric, not the random
batch estimate used during training. The benchmark compares identical greedy decoding
with KV caching enabled and disabled. CUDA timings synchronize around each measurement;
CPU results are reported when CUDA is unavailable. Do not compare measurements across
different devices or generation settings as if they were controlled.

## Historical results from the original repository

The source project recorded a 13,792,128-parameter model, 8,000 training steps on a
200,000-story TinyStories subset, and a reported 6.32 perplexity on a 2,000-story
deduplicated held-out test subset. Seven documented ablations reported 7.54 validation
perplexity at context length 512 versus 8.69 for the context-256 baseline.

These are **historical results from the original repository**, not results freshly
reproduced by this new repository. The original project also recorded 10 passing
checks and a data-overlap audit. Re-run the commands above and save their JSON outputs
before presenting new metrics as reproduced results.

**Ablation caveat:** the historical variants were compared at the same number of
optimizer steps, not at matched token or compute budgets. A context-512 run processes
more tokens per step than a context-256 run, so the reported 13.2% perplexity difference
is an observed result under that training setup, not an isolated causal estimate of
context length. A rigorous architecture comparison should control tokens or wall-clock
compute and repeat runs across seeds.

## Repository layout

```
src/
  model.py       Transformer architecture and generation
  tokenizer.py   Byte-level BPE training and encoding
  data.py        Dataset loading and batch sampling
  checkpoint.py  Atomic checkpointing and RNG state
  export.py      Compact weights-only inference export
  train.py       Training loop
  evaluate.py    Deterministic corpus-level perplexity
  benchmark.py   KV-cache performance benchmark
  generate.py    Validated command-line generation
configs/
  smoke.yaml     Small CPU smoke test
  small.yaml     Full TinyStories configuration
tests/           Unit and edge-case tests
notebooks/       Colab training and evaluation workflow
.github/         CI workflow
```

## API serving

Export the training checkpoint without optimizer or RNG state, then run the API:

```bash
python -m src.export --checkpoint checkpoints/ckpt_step_8000.pt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API uses a weights-only inference artifact and loads it with PyTorch's
`weights_only=True` option. The exporter reads a trusted training checkpoint and
writes `checkpoints/model_inference.pt`, which is smaller and contains only model
weights, config, format version, and training step.

The service exposes `GET /health` and `POST /generate`. Set `MODEL_PATH`,
`TOKENIZER_PATH`, and `CONFIG_PATH` to override the defaults.

Build and run the lightweight CPU-only container (mount the model artifacts because
large checkpoints and tokenizer files are intentionally excluded from the image):

```bash
docker build -t slm-from-scratch .
docker run --rm -p 8000:8000 \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  slm-from-scratch
```

The container installs only the serving dependencies from `requirements-server.txt`.

## Limitations

This is a small language model trained for next-token prediction, not an instruction-
tuned assistant. The TinyStories domain is narrow; outputs can be repetitive or
grammatically imperfect. The model has no retrieval, tool use, alignment, or factual
guarantees. Training data licensing and intended use should be reviewed before
redistribution of trained weights.

## License

MIT. See [LICENSE](LICENSE).

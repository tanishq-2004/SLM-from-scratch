# Experiment protocol

## Baseline reproduction

1. Install dependencies and run the CPU smoke test first.
2. Train with `configs/small.yaml` on a documented GPU/runtime.
3. Keep the checkpoint, tokenizer, config, console log, and environment versions together.
4. Run `python build_train_hashes.py` to fingerprint the exact 200,000-story
   training subset, then run `src.evaluate --dedupe` on the held-out split and
   preserve the JSON output. This replaces exact train-overlap stories with unused
   stories from the same official validation partition.
5. Run `src.benchmark` with a fixed prompt and generation length.

## Reporting rules

- Report token-weighted corpus perplexity separately from random-batch training-time
  validation perplexity.
- State split construction, number of stories, number of scored tokens, context length,
  checkpoint, and device.
- KV-cache comparisons must use the same checkpoint, prompt, greedy decoding mode,
  generated token count, warmup count, and device.
- Include median latency and all measured samples. Synchronize CUDA around timing.
- Compare ablations under a declared token or wall-clock budget. Equal optimizer steps
  alone do not imply equal compute when context length or architecture changes.
- Never mix historical source-repository results with fresh measurements from this repo.

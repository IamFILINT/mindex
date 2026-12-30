# mindex

A modular AI runtime in pure Rust: a **decision model with an internal thinking chain**, built from file-based pieces, CPU-only, trains on your own data.

## What it is

`mindex` is not one fixed model. It's a runtime that assembles **swappable pieces** — tokenizer, encoder, decision head — into a decision model that:

- Takes a **state** (text / JSON / text array)
- Runs one or more **typed questions** in parallel: `noul` (yes/no), `choice` (pick one), `score` (rate on a scale), `thinking` (internal chain-of-thought trace)
- Returns **typed answers with probabilities and calibrated confidence**
- Optionally returns an internal **thinking trace**; decisions use the pooled state directly, with no hash noise

The same core can behave as a decision model, a small generative LLM, or a hybrid that thinks internally before deciding.

## Why

- **No GPU, no big RAM**: pure Rust CPU math, tiny footprint, trains on commodity hardware.
- **Everything is a file**: model config, vocab, weights, head configs live as files under `pieces/`. Swap a piece directory to change behavior without rewriting code.
- **Trains on your data**: `cargo run -- train` builds a tokenizer + initializes pieces from your `.txt` files.
- **CI-compiled**: builds and tests run on GitHub Actions, not locally required.

## Quick start

```bash
# 1. Initialize empty pieces
cargo run -- init --out pieces

# 2. Train tokenizer + init pieces from your text files
mkdir -p data && echo "your training text" > data/train.txt
cargo run -- train --data data --out pieces --max-vocab 2048 --dim 128 --layers 2 --heads 4

# 3. Run a decision
cargo run -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

Example output:

```json
{
  "answers": [
    { "id": "needs_human", "noul": 0.92, "confidence": 0.84, "type": "Noul" },
    { "id": "route", "selected": "technical", "confidence": 0.71, "type": "Choice" },
    { "id": "urgency", "score": 1.62, "confidence": 0.78, "probabilities": [["low", 0.05], ["medium", 0.28], ["high", 0.67]], "type": "Score" }
  ],
  "thinking": "Thinking about ... via urgency assessment ...",
  "elapsed_ms": 3
}
```

## Project layout

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (swappable)
  encoder/     config.json + weights.json            (swappable)
  head/        config.json + weights.json            (swappable)
data/          your .txt training files
src/           pure Rust implementation
.github/workflows/ci.yml  GitHub Actions: build + test + clippy
```

## Question types

| Type | Purpose | Output |
|------|---------|--------|
| `noul` | yes/no judgment | probability of true + confidence |
| `choice` | pick from options | selected choice + per-option probabilities + confidence (uses the option text as a learned residual) |
| `score` | rate on ordered scale | expected score + level probabilities + confidence (trained on low/medium/high) |
| `thinking` | internal trace | thought string + confidence (diagnostic only; does not change decisions) |

## CI

GitHub Actions installs stable Rust, builds in release mode, runs `cargo test`, and runs clippy on every push/PR.

The manual `train-large` job trains the model only on CI:

1. `scripts/prepare_external_data.py` builds the MLM corpus and merged route data from CLINC and `data/external/`.
2. `train` trains a subword tokenizer (BPE-style merges with a character fallback, vocab 6144) and runs MLM pretraining on the merged corpus (dim 96, 2 layers, 4 heads). Old word-level tokenizers still load and encode the same way.
3. `train-decisions` runs supervised fine-tuning on the merged route set. It uses label smoothing for calibration (not on `needs_human`), an option-text residual on the choice head, balanced route weights, a push-pull alignment loss, dropout, weight decay, and warm-up with cosine learning-rate decay. Pooling uses a small learned attention gate over tokens (97 numbers, zero-initialized so older models keep mean pooling). Then `eval` scores the CLINC test split and a mapped external held-out split. `eval` reports accuracy, ECE (expected calibration error), and Brier score for each question type.
4. The trained model is uploaded as the `mindex-trained-model` artifact.

## License

MIT

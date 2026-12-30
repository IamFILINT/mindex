# mindex

**Languages:** [English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [فارسی](README.fa.md) · [العربية](README.ar.md)

A modular AI runtime in pure Rust: a **decision model with typed questions**, built from file-based pieces, CPU-only, trains on your own data.

## What it is

`mindex` is not one fixed model. It's a runtime that assembles **swappable pieces** — tokenizer, encoder, decision head — into a decision model that:

- Takes a **state** (text / JSON / text array)
- Runs one or more **typed questions** in parallel: `noul` (yes/no), `choice` (pick one), `score` (rate on a scale), `thinking` (diagnostic trace)
- Returns **typed answers with probabilities and confidence scores**
- Optionally returns an internal **thinking trace**; decisions use the pooled state directly, with no hash noise

The encoder is pretrained with masked language modeling. The decision head maps the pooled state to typed answers; it does not generate free text.

## Why

- **No GPU, no big RAM**: pure Rust CPU math, tiny footprint, trains on commodity hardware.
- **Everything is a file**: model config, vocab, weights, head configs live as files under `pieces/`. Swap a piece directory to change behavior without rewriting code.
- **Trains on your data**: `cargo run -- train` builds a tokenizer and pretrains the encoder from your `.txt` files.
- **CI-compiled**: builds and tests run on GitHub Actions, not locally required.

## Quick start

```bash
# 1. Train tokenizer + MLM encoder, and write pieces
mkdir -p sample && echo "production returning 500 errors" > sample/train.txt
cargo run --release -- train --data sample --out pieces --max-vocab 6144 --dim 96 --layers 2 --heads 4 --epochs 3

# 2. Run a decision
cargo run --release -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

To train the decision heads on labeled data, run `train-decisions` on pieces from `train`. The CI section below shows the full command. It loads the pieces and saves updated pieces.

Short example output (probabilities shortened, values illustrative):

```json
{
  "answers": [
    {
      "Thinking": {
        "id": "think",
        "thought": "Thinking about 'Think about the best action for this state.' via urgency assessment ...",
        "confidence": 0.8
      }
    },
    {
      "Noul": { "id": "needs_human", "noul": 0.99999, "confidence": 0.99999 }
    },
    {
      "Choice": {
        "id": "route",
        "selected": "report_lost_card",
        "confidence": 0.89,
        "probabilities": [["report_lost_card", 0.89], ["account_blocked", 0.01]]
      }
    },
    {
      "Score": {
        "id": "urgency",
        "score": 1.95,
        "legend": ["low", "medium", "high"],
        "probabilities": [["low", 0.016], ["medium", 0.015], ["high", 0.969]],
        "confidence": 0.969
      }
    }
  ],
  "thinking": "Thinking about ...",
  "elapsed_ms": 0
}
```

## Project layout

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (swappable)
  encoder/     config.json + weights.json            (swappable)
  head/        config.json + weights.json            (swappable)
  full/        model.json + weights.json             (coherent bundle)
data/          your .txt training files and CLINC splits
data/external/ public intent datasets (see data/external/README.md)
scripts/       data preparation helpers
tests/         integration tests
src/           pure Rust implementation
.github/workflows/ci.yml  GitHub Actions: build + test + clippy + CI training
```

## Question types

| Type | Purpose | Output |
|------|---------|--------|
| `noul` | yes/no judgment | probability of true + confidence |
| `choice` | pick from options | selected choice + per-option probabilities + confidence (uses the option text as a learned residual) |
| `score` | rate on ordered scale | expected score + level probabilities + confidence (trained on low/medium/high) |
| `thinking` | diagnostic trace | thought string + confidence (does not change decisions) |

## CI

GitHub Actions installs stable Rust, builds in release mode, runs `cargo test --release`, and runs clippy (warnings only) on every push/PR.

The manual `train-large` job trains the model only on CI:

1. `scripts/prepare_external_data.py` builds the MLM corpus and merged route data from CLINC and `data/external/`.
2. `train` runs MLM pretraining on the merged corpus (vocab 6144, dim 96, 2 layers, 4 heads).
3. `train-decisions` runs supervised fine-tuning on the merged route set. It uses label smoothing for calibration (not on `needs_human`), an option-text residual on the choice head, balanced route weights, a push-pull alignment loss, dropout, weight decay, and warm-up with cosine learning-rate decay. Pooling uses a small learned attention gate over tokens (96 numbers, zero-initialized so older models keep mean pooling). Then `eval` scores the CLINC test split and a mapped external held-out split. `eval` reports accuracy, ECE (expected calibration error), and Brier score for each question type.
4. The trained model is uploaded as the `mindex-trained-model` artifact.

## License

MIT

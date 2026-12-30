# External intent datasets

These files are public intent-classification datasets downloaded for training.
Each `.jsonl` file has one example per line with `text` and `intent`.
Some files also have `domain`, `origin`, or `source_dataset`.

The text and intent values are kept close to the source data.
Do not merge labels from different datasets directly: intent names are dataset-specific.

## Downloaded data

| Folder | Rows | Intents | Splits | License | Source |
|---|---:|---:|---|---|---|
| `banking77/` | 13,083 | 77 | train 10,003 / test 3,080 | CC-BY-4.0 | [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), arXiv:2003.04807 |
| `massive_en/` | 16,521 | 60 | train 11,514 / validation 2,033 / test 2,974 | CC-BY-4.0 | [alexa/massive](https://github.com/alexa/massive), [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent) (English only), arXiv:2204.08582 |
| `hwu64/` | 25,685 | 68 | all | CC-BY-4.0 | [xliuhw/NLU-Evaluation-Data](https://github.com/xliuhw/NLU-Evaluation-Data), arXiv:1903.05566 |
| `snips/` | 14,484 | 7 | train 13,084 / validation 700 / test 700 | CC0-1.0 | SNIPS 2017, via [Few-Shot-Intent-Detection](https://github.com/jianguoz/Few-Shot-Intent-Detection) |
| `bitext_customer_support/` | 26,872 | 27 | all | CDLA-Sharing-1.0 | [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) |
| `hint3/` | 3,769 | 104 | train 1,398 / test 2,371 | ODbL-1.0 | [hellohaptik/HINT3](https://github.com/hellohaptik/HINT3) v2 |
| `bavard_nlu_meta/` | 83,410 | 1,617 | all | mixed, see below | [bavard-ai/nlu-meta-dataset](https://github.com/bavard-ai/nlu-meta-dataset) |

Total new rows: 183,824. Files are about 24 MB.

## Existing CLINC data in `data/`

CLINC150 is already in the repo as `data/intent_train.txt`, `data/intent_val.txt`, and `data/intent_test.txt`:
22,500 in-scope rows, 150 intents, CC-BY-3.0.

## Notes per dataset

- `banking77`: banking support queries. Intent names come from the Hugging Face label names.
- `massive_en`: English assistant queries. The full MASSIVE release has 51 languages; only English was downloaded.
- `hwu64`: 31 rows from the 25,716-row source were dropped because text or intent was empty. The intent label is `scenario:intent` (for example `alarm:set`).
- `snips`: personal assistant queries with 7 intents.
- `bitext_customer_support`: customer service questions with template placeholders such as `{{Order Number}}`. `domain` is the category field from the source.
- `hint3`: e-commerce support data from 3 bots (`curekart`, `powerplay11`, `sofmattress`), stored in `domain`. Intent names are uppercase.
- `bavard_nlu_meta`: joined format from 6 sources, with `source_dataset`, `origin`, and `domain` fields. 802 rows with empty text or intent were dropped (84,212 raw rows).
  Rows by source: CLINC150 15,000; DSTC8-SGD 57,582; HINT3 1,736; HWU64 3,938; MultiWOZ 2.2 1,246; Taskmaster2 3,908.
  Licenses: CLINC150 CC-BY-3.0; DSTC8-SGD CC-BY-SA-4.0; HINT3 ODbL-1.0; HWU64 CC-BY-4.0; MultiWOZ 2.2 MIT; Taskmaster2 CC-BY-SA-4.0.
  This folder overlaps with the standalone CLINC, HWU64, and HINT3 downloads. Remove duplicates before merging.

## Use in training

`scripts/prepare_external_data.py` reads these folders and writes files under `data/generated/` (gitignored):

- `mlm_corpus.txt`: normalized and deduplicated text from CLINC train+val plus up to 6,000 rows per external dataset folder. It is used to train the subword tokenizer and for MLM pretraining. Current output: 57,420 lines.
- `intent_train_merged.txt`: CLINC train+val (deduplicated against the CLINC test set) plus mapped assistant rows from `massive_en`, `hwu64`, and `snips`. Up to 300 external rows per CLINC route are added. External rows get the majority `needs_human` and `priority` labels of their mapped CLINC route. Rows without a clear CLINC match are skipped. Current output: 25,282 rows.
- `intent_ext_eval.txt`: held-out mapped rows from MASSIVE/SNIPS validation+test and a 10% hash split of HWU64, with duplicates against training and the CLINC test set removed. Current output: 3,780 rows.

Text is lowercased and stripped to lowercase letters, digits, and single spaces to match the CLINC format. The tokenizer applies the same normalization when it encodes text.
The other datasets (`banking77`, `bitext_customer_support`, `hint3`, `bavard_nlu_meta`) are used only in the MLM corpus because their intent labels do not match the CLINC 150 routes.

A `train-large` run trains the tokenizer and MLM encoder on `mlm_corpus.txt`, then fine-tunes the decision heads on `intent_train_merged.txt`. It evaluates on `intent_test.txt` and `intent_ext_eval.txt`.

## Datasets not downloaded

- ATIS: the original data is LDC-licensed and is not free to redistribute.
- Skit-S2I: CC-BY-NC-4.0 (non-commercial only).

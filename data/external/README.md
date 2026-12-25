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

## Datasets not downloaded

- ATIS: the original data is LDC-licensed and is not free to redistribute.
- Skit-S2I: CC-BY-NC-4.0 (non-commercial only).

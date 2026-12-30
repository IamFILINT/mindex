# mindex

**اللغات:** [English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [فارسی](README.fa.md) · [العربية](README.ar.md)

runtime ماژولار AI بـ Rust خالص: **نموذج قرار مع أسئلة مُطبّنة**، مبنٍ من pieces
ملفية، CPU-only، يُدرَّب على بياناتك.

## ما هو

`mindex` ليس نموذجاً ثابتاً واحداً. إنه runtime يجمع **pieces قابلة للتبديل** —
tokenizer و encoder و decision head — في نموذج قرار ي:

- يأخذ **state** (نص / JSON / مصفوفة نص)
- يُشغّل سؤالاً أو أكثر **مُطبّناً** بالموازاة: `noul` (نعم/لا)، `choice`
  (اختر واحداً)، `score` (قيّم على مقياس)، `thinking` (trace تشخيصي)
- يُرجع **إجابات مُطبّنة مع احتمالات ودرجات ثقة**
- يُرجع اختيارياً **thinking trace** داخلياً؛ القرارات تستخدم pooled state
  مباشرة، بدون hash noise

encoder مُدرَّب مسبقاً بـ masked language modeling. decision head يُطابق pooled
state إلى إجابات مُطبّنة؛ لا يُولّد نصاً حراً.

## لماذا

- **بدون GPU، بدون RAM كبير**: رياضيات CPU خالصة بـ Rust، footprint صغير،
  يُدرَّب على hardware commodity.
- **كل شيء ملف**: config النموذج و vocab و weights و configs الرؤوس تعيش
  كملفات تحت `pieces/`. بدّل دليل piece لتغيير السلوك دون إعادة كتابة الكود.
- **يُدرَّب على بياناتك**: `cargo run -- train` يبني tokenizer ويُدرّب encoder
  مسبقاً من ملفات `.txt` الخاصة بك.
- **CI-compiled**: البناءات والاختبارات تعمل في GitHub Actions، محلية غير مطلوبة.

## شروع سريع

```bash
# 1. تدريب tokenizer + MLM encoder، وكتابة pieces
mkdir -p sample && echo "production returning 500 errors" > sample/train.txt
cargo run --release -- train --data sample --out pieces --max-vocab 6144 --dim 96 --layers 2 --heads 4 --epochs 3

# 2. تشغيل قرار
cargo run --release -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

لتدريب decision heads على بيانات مُعلَّمة، شغّل `train-decisions` على pieces من
`train`. قسم CI أدناه يعرض الأمر الكامل. يُحمّل pieces ويحفظ pieces مُحدَّثة.

مخرج مثال مختصر (الاحتمالات مُختصرة، القيم illustrative):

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

## هيكل المشروع

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (قابل للتبديل)
  encoder/     config.json + weights.json            (قابل للتبديل)
  head/        config.json + weights.json            (قابل للتبديل)
  full/        model.json + weights.json             (bundle متسق)
data/          ملفات .txt التدريب الخاصة بك و CLINC splits
data/external/ datasets intent عامة (انظر data/external/README.md)
scripts/       مساعدات تحضير البيانات
tests/         اختبارات integration
src/           تطبيق Rust خالص
.github/workflows/ci.yml  GitHub Actions: بناء + اختبار + clippy + تدريب CI
```

## أنواع الأسئلة

| النوع | الغرض | المخرج |
|------|---------|--------|
| `noul` | حكم نعم/لا | احتمال true + ثقة |
| `choice` | اختر من الخيارات | choice المحدد + احتمالات per-option + ثقة (يستخدم نص option كـ learned residual) |
| `score` | قيّم على مقياس مرتب | score متوقع + احتمالات مستوى + ثقة (مُدرَّب على low/medium/high) |
| `thinking` | trace تشخيصي | سلسلة thought + ثقة (لا يغير القرارات) |

## CI

GitHub Actions يثبت stable Rust، ويُبني في release mode، ويشغّل `cargo test --release`،
ويشغّل clippy (warnings only) على كل push/PR.

job `train-large` اليدوي يُدرّب النموذج فقط في CI:

1. `scripts/prepare_external_data.py` يبني MLM corpus و merged route data من CLINC
   و `data/external/`.
2. `train` يُشغّل MLM pretraining على corpus المُدمج (vocab 6144، dim 96، 2 طبقات،
   4 heads).
3. `train-decisions` يُشغّل supervised fine-tuning على route set المُدمج. يستخدم
   label smoothing للمعايرة (ليس على `needs_human`)، option-text residual على
   choice head، أوزان route متوازنة، push-pull alignment loss، dropout، weight
   decay، و warm-up مع cosine LR decay. Pooling يستخدم small learned attention
   gate over tokens (96 عدد، zero-initialized so older models keep mean pooling).
   ثم `eval` يُقيّم CLINC test split و mapped external held-out split. `eval`
   يُبلّغ accuracy و ECE (expected calibration error) و Brier score لكل نوع سؤال.
4. النموذج المُدرَّب يُحمَّل كـ artifact `mindex-trained-model`.

## الترخيص

MIT
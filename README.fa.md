# mindex

**زبان‌ها:** [English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [فارسی](README.fa.md) · [العربية](README.ar.md)

یک runtime ماژولار AI در Rust خالص: **یک مدل تصمیم‌گیری با سؤالات تایپ‌دار**،
ساخته‌شده از قطعات فایل‌محور، فقط CPU، روی داده‌های خودتان آموزش می‌بیند.

## چیست

`mindex` یک مدل ثابت نیست. این یک runtime است که **قطعات قابل تعویض** —
tokenizer، encoder، decision head — را در یک مدل تصمیم‌گیری مونتاژ می‌کند که:

- یک **state** می‌گیرد (متن / JSON / آرایه متن)
- یک یا چند **سؤال تایپ‌دار** را به صورت موازی اجرا می‌کند: `noul` (بله/خیر)،
  `choice` (یکی را انتخاب کن)، `score` (امتیاز روی یک مقیاس)، `thinking`
  (trace تشخیصی)
- **پاسخ‌های تایپ‌دار با احتمالات و امتیازهای اطمینان** برمی‌گرداند
- به صورت اختیاری یک **trace تفکر** داخلی برمی‌گرداند؛ تصمیم‌ها مستقیماً از
  pooled state استفاده می‌کنند، بدون نویز hash

encoder با masked language modeling پیش‌آموزش می‌بیند. decision head pooled state
را به پاسخ‌های تایپ‌دار نگاشت می‌کند؛ متن آزاد تولید نمی‌کند.

## چرا

- **بدون GPU، بدون RAM زیاد**: ریاضیات خالص CPU در Rust، ردپای کوچک، روی
  سخت‌افزار معمولی آموزش می‌بیند.
- **همه چیز فایل است**: config مدل، vocab، weights، configهای head به صورت
  فایل زیر `pieces/` زندگی می‌کنند. یک دایرکتوری piece را عوض کنید تا رفتار را
  بدون بازنویسی کد تغییر دهید.
- **روی داده‌های شما آموزش می‌بیند**: `cargo run -- train` یک tokenizer می‌سازد
  و encoder را از فایل‌های `.txt` شما پیش‌آموزش می‌دهد.
- **CI-compile شده**: بیلدها و تست‌ها در GitHub Actions اجرا می‌شوند، محلی
  لازم نیست.

## شروع سریع

```bash
# 1. آموزش tokenizer + MLM encoder و نوشتن pieces
mkdir -p sample && echo "production returning 500 errors" > sample/train.txt
cargo run --release -- train --data sample --out pieces --max-vocab 6144 --dim 96 --layers 2 --heads 4 --epochs 3

# 2. اجرای یک تصمیم
cargo run --release -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

برای آموزش decision headها روی داده‌های labelدار، `train-decisions` را روی
pieces حاصل از `train` اجرا کنید. بخش CI پایین دستور کامل را نشان می‌دهد. آن
pieces را بارگذاری می‌کند و pieces به‌روزرسانی‌شده را ذخیره می‌کند.

خروجی مثال کوتاه (احتمالات کوتاه‌شده، مقادیر illustrative):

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

## ساختار پروژه

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (قابل تعویض)
  encoder/     config.json + weights.json            (قابل تعویض)
  head/        config.json + weights.json            (قابل تعویض)
  full/        model.json + weights.json             (bundle coerent)
data/          فایل‌های .txt آموزش شما و CLINC splits
data/external/ دیتاست‌های intent عمومی (data/external/README.md را ببینید)
scripts/       کمک‌کننده‌های آماده‌سازی داده
tests/         تست‌های یکپارچگی
src/           پیاده‌سازی خالص Rust
.github/workflows/ci.yml  GitHub Actions: بیلد + تست + clippy + آموزش CI
```

## انواع سؤال

| نوع | کاربرد | خروجی |
|------|---------|--------|
| `noul` | قضاوت بله/خیر | احتمال true + اطمینان |
| `choice` | انتخاب از گزینه‌ها | گزینه انتخاب‌شده + احتمالات هر گزینه + اطمینان (از متن گزینه به عنوان residual آموخته‌شده استفاده می‌کند) |
| `score` | امتیاز روی مقیاس مرتب | امتیاز مورد انتظار + احتمالات سطح + اطمینان (روی low/medium/high آموزش داده شده) |
| `thinking` | trace تشخیصی | رشته thought + اطمینان (تصمیم‌ها را تغییر نمی‌دهد) |

## CI

GitHub Actions Rust stable را نصب می‌کند، در حالت release بیلد می‌کند، `cargo test --release` را اجرا می‌کند و clippy (فقط هشدارها) را روی هر push/PR اجرا می‌کند.

job دستی `train-large` مدل را فقط در CI آموزش می‌دهد:

1. `scripts/prepare_external_data.py` corpus MLM و داده‌های route ادغام‌شده را از
   CLINC و `data/external/` می‌سازد.
2. `train` پیش‌آموزش MLM را روی corpus ادغام‌شده اجرا می‌کند (vocab 6144، dim 96،
   2 لایه، 4 head).
3. `train-decisions` fine-tuning supervised را روی route set ادغام‌شده اجرا می‌کند.
   از label smoothing برای کالیبراسیون (نه روی `needs_human`)، residual متن گزینه
   روی head choice، وزن‌های route متعادل، push-pull alignment loss، dropout،
   weight decay و warm-up با cosine LR decay استفاده می‌کند. Pooling از یک
   attention gate کوچک آموخته‌شده روی tokenها (96 عدد، صفر-مقداردهی اولیه تا
   مدل‌های قدیمی mean pooling را نگه دارند) استفاده می‌کند. سپس `eval` روی CLINC
   test split و یک held-out split خارجی mapشده امتیازدهی می‌کند. `eval` دقت،
   ECE (expected calibration error) و Brier score را برای هر نوع سؤال گزارش می‌دهد.
4. مدل آموزش‌دیده به عنوان artifact `mindex-trained-model` آپلود می‌شود.

## مجوز

MIT
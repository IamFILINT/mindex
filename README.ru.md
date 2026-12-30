# mindex

**Языки:** [English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [فارسی](README.fa.md) · [العربية](README.ar.md)

Модульный ИИ-рантайм на чистом Rust: **модель решений с типизированными
вопросами**, собранная из файловых кусков, только CPU, обучается на ваших данных.

## Что это

`mindex` — это не одна фиксированная модель. Это рантайм, который собирает
**взаимозаменяемые куски** — токенизатор, энкодер, голову решений — в модель
решений, которая:

- Принимает **состояние** (текст / JSON / массив текста)
- Запускает один или несколько **типизированных вопросов** параллельно: `noul`
  (да/нет), `choice` (выбрать один), `score` (оценить по шкале), `thinking`
  (диагностическая трасса)
- Возвращает **типизированные ответы с вероятностями и оценками уверенности**
- Опционально возвращает внутреннюю **трассу размышления**; решения используют
  объединённое состояние напрямую, без хеш-шума

Энкодер предобучен с masked language modeling. Голова решений отображает
объединённое состояние в типизированные ответы; она не генерирует свободный текст.

## Зачем

- **Без GPU, без большого RAM**: чистая математика на CPU в Rust, крошечный
  след, обучается на обычном оборудовании.
- **Всё — файлы**: конфиг модели, словарь, веса, конфиги голов живут как файлы
  под `pieces/`. Замените каталог куска, чтобы изменить поведение без
  переписывания кода.
- **Обучается на ваших данных**: `cargo run -- train` строит токенизатор и
  предобучает энкодер из ваших `.txt` файлов.
- **CI-компилируемо**: сборки и тесты выполняются в GitHub Actions, локально не
  требуются.

## Быстрый старт

```bash
# 1. Обучить токенизатор + MLM энкодер и записать куски
mkdir -p sample && echo "production returning 500 errors" > sample/train.txt
cargo run --release -- train --data sample --out pieces --max-vocab 6144 --dim 96 --layers 2 --heads 4 --epochs 3

# 2. Запустить решение
cargo run --release -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

Чтобы обучить головы решений на размеченных данных, запустите `train-decisions`
на кусках из `train`. Раздел CI ниже показывает полную команду. Он загружает
кус pieces и сохраняет обновлённые куски.

Краткий пример вывода (вероятности сокращены, значения иллюстративны):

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

## Структура проекта

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (взаимозаменяемо)
  encoder/     config.json + weights.json            (взаимозаменяемо)
  head/        config.json + weights.json            (взаимозаменяемо)
  full/        model.json + weights.json             (согласованный бандл)
data/          ваши .txt файлы обучения и CLINC сплиты
data/external/ публичные датасеты намерений (см. data/external/README.md)
scripts/       помощники подготовки данных
tests/         интеграционные тесты
src/           чистая реализация на Rust
.github/workflows/ci.yml  GitHub Actions: сборка + тесты + clippy + обучение в CI
```

## Типы вопросов

| Тип | Назначение | Вывод |
|------|---------|--------|
| `noul` | суждение да/нет | вероятность true + уверенность |
| `choice` | выбрать из вариантов | выбранный вариант + вероятности по вариантам + уверенность (использует текст варианта как обученный residual) |
| `score` | оценить по упорядоченной шкале | ожидаемая оценка + вероятности уровней + уверенность (обучено на low/medium/high) |
| `thinking` | диагностическая трасса | строка мысли + уверенность (не меняет решения) |

## CI

GitHub Actions устанавливает stable Rust, собирает в release-режиме, запускает
`cargo test --release` и clippy (только предупреждения) при каждом push/PR.

Ручная задача `train-large` обучает модель только в CI:

1. `scripts/prepare_external_data.py` строит MLM-корпус и объединённые route-данные
   из CLINC и `data/external/`.
2. `train` запускает MLM-предобучение на объединённом корпусе (словарь 6144,
   dim 96, 2 слоя, 4 головы).
3. `train-decisions` запускает supervised fine-tuning на объединённом route-наборе.
   Использует label smoothing для калибровки (не на `needs_human`), option-text
   residual на голове choice, сбалансированные веса route, push-pull alignment
   loss, dropout, weight decay и warm-up с cosine LR decay. Пулинг использует
   небольшой обучаемый attention gate по токенам (96 чисел, инициализированных
   нулём, чтобы старые модели сохраняли mean pooling). Затем `eval` оценивает
   CLINC test split и замапленный внешний held-out split. `eval` сообщает
   accuracy, ECE (expected calibration error) и Brier score для каждого типа
   вопроса.
4. Обученная модель загружается как артефакт `mindex-trained-model`.

## Лицензия

MIT
# mindex

**语言：** [English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [فارسی](README.fa.md) · [العربية](README.ar.md)

纯 Rust 的模块化 AI 运行时：**带类型化问题的决策模型**，由文件化 pieces 组成，
仅 CPU，用你自己的数据训练。

## 它是什么

`mindex` 不是单一固定模型。它是一个运行时，将**可交换的 pieces** —— tokenizer、
encoder、decision head —— 组装成决策模型，它：

- 接收一个 **state**（文本 / JSON / 文本数组）
- 并行运行一个或多个 **类型化问题**：`noul`（是/否）、`choice`（选一个）、
  `score`（按刻度评分）、`thinking`（诊断 trace）
- 返回 **带概率和置信度分数的类型化答案**
- 可选返回内部 **thinking trace**；决策直接使用 pooled state，无 hash 噪声

encoder 用 masked language modeling 预训练。decision head 将 pooled state 映射
为类型化答案；它不生成自由文本。

## 为什么

- **无 GPU、无大 RAM**：纯 Rust CPU 数学，体积小，可在普通硬件上训练。
- **一切皆文件**：模型 config、vocab、weights、head configs 作为文件位于
  `pieces/` 下。交换一个 piece 目录即可改变行为，无需重写代码。
- **用你的数据训练**：`cargo run -- train` 从你的 `.txt` 文件构建 tokenizer
  并预训练 encoder。
- **CI 编译**：构建和测试在 GitHub Actions 运行，本地无需。

## 快速开始

```bash
# 1. 训练 tokenizer + MLM encoder，并写入 pieces
mkdir -p sample && echo "production returning 500 errors" > sample/train.txt
cargo run --release -- train --data sample --out pieces --max-vocab 6144 --dim 96 --layers 2 --heads 4 --epochs 3

# 2. 运行决策
cargo run --release -- decide --pieces pieces --state "production returning 500s, three failed deploys"
```

要在标注数据上训练 decision heads，对 `train` 产生的 pieces 运行
`train-decisions`。下面的 CI 部分展示完整命令。它加载 pieces 并保存更新后的
pieces。

简短示例输出（概率已缩短，值为示意）：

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

## 项目结构

```
pieces/
  tokenizer/   config.json + vocab/tokenizer.json   (可交换)
  encoder/     config.json + weights.json            (可交换)
  head/        config.json + weights.json            (可交换)
  full/        model.json + weights.json             (一致的 bundle)
data/          你的 .txt 训练文件和 CLINC splits
data/external/ 公开 intent datasets（见 data/external/README.md）
scripts/       数据准备助手
tests/         集成测试
src/           纯 Rust 实现
.github/workflows/ci.yml  GitHub Actions：构建 + 测试 + clippy + CI 训练
```

## 问题类型

| 类型 | 用途 | 输出 |
|------|---------|--------|
| `noul` | 是/否判断 | true 的概率 + 置信度 |
| `choice` | 从选项中选一个 | 选中的 choice + 每选项概率 + 置信度（使用 option 文本作为 learned residual） |
| `score` | 按有序刻度评分 | 期望分数 + 级别概率 + 置信度（训练于 low/medium/high） |
| `thinking` | 诊断 trace | thought 字符串 + 置信度（不改变决策） |

## CI

GitHub Actions 安装 stable Rust，以 release 模式构建，运行 `cargo test --release`，
并在每次 push/PR 上运行 clippy（仅警告）。

手动 `train-large` job 仅在 CI 上训练模型：

1. `scripts/prepare_external_data.py` 从 CLINC 和 `data/external/` 构建 MLM 语料
   和合并的 route 数据。
2. `train` 在合并语料上运行 MLM 预训练（vocab 6144，dim 96，2 层，4 头）。
3. `train-decisions` 在合并 route set 上运行 supervised fine-tuning。使用 label
   smoothing 校准（不对 `needs_human`），choice head 上的 option-text residual，
   平衡的 route weights，push-pull alignment loss，dropout，weight decay，以及
   warm-up + cosine LR decay。Pooling 使用一个小型 learned attention gate over
   tokens（96 个数，零初始化，使旧模型保持 mean pooling）。然后 `eval` 在
   CLINC test split 和映射的外部 held-out split 上评分。`eval` 报告每种问题
   类型的 accuracy、ECE（expected calibration error）和 Brier score。
4. 训练好的模型作为 `mindex-trained-model` artifact 上传。

## 许可

MIT
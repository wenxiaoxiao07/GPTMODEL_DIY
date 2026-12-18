# GPTMODEL_DIY

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

一个从零实现的 GPT 风格语言模型项目，用便于阅读的 PyTorch 代码展示因果自注意力、
语言模型预训练、文本生成和二分类微调。项目受 Sebastian Raschka 的
[LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 启发，适合学习源码和小规模实验，
不是生产级训练框架。

## 快速开始

需要 Python 3.9 或更高版本。PyTorch、Transformers 等依赖由 `pyproject.toml` 管理；
有 CUDA 或 MPS 时，`--device auto` 会优先使用对应设备。

```bash
git clone https://github.com/wenxiaoxiao07/GPTMODEL_DIY.git
cd GPTMODEL_DIY
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
gpt-diy --version
```

不使用命令入口时，可以用 `python -m gpt_diy`。各子命令的完整参数可通过
`gpt-diy <command> --help` 查看。

默认 tokenizer 为 `gpt2`，首次使用会下载分词器文件，而不是预训练模型权重。
离线环境请提前准备缓存或本地 tokenizer，并通过 `--tokenizer` 指定。

> 以下多行命令使用 Bash 的 `\` 续行；PowerShell 请写成一行，或把 `\` 换成反引号。

## 使用示例

### 1. 训练语言模型并生成文本

准备一个 UTF-8 文本文件，例如 `data/corpus.txt`。不传 `--val-file` 时，默认将末尾
10% 的 token 用作验证集。

```bash
gpt-diy train-lm \
  --train-file data/corpus.txt \
  --checkpoint-dir checkpoints/lm \
  --max-iters 1000
```

训练后目录中会生成 `best_model.pt`、`last_model.pt` 和 `train_log.jsonl`。使用最佳检查点生成：

```bash
gpt-diy generate \
  --checkpoint checkpoints/lm/best_model.pt \
  --prompt "The meaning of education is" \
  --max-new-tokens 80 \
  --temperature 0.8 \
  --top-k 40
```

不传 `--checkpoint` 时，会按默认结构创建随机初始化模型，仅用于检查流程。传入检查点时，
请使用与训练时相同的 tokenizer。

### 2. 准备二分类数据

原始 CSV 的第一列是标签（`0` 或 `1`），第二列是文本：

```csv
label,text
0,This book was disappointing.
1,This book was thoughtful and well written.
```

```bash
gpt-diy prepare-data data/raw.csv --output-dir data/processed
```

命令会清洗数据，并默认按 8:1:1 生成 `processed.jsonl`、`train.jsonl`、`val.jsonl` 和
`test.jsonl`。如果数据已经是 JSONL，可跳过此步，训练时用 `--text-column` 和
`--label-column` 指定列名。

### 3. 微调与预测

```bash
gpt-diy train-classifier \
  --checkpoint checkpoints/lm/best_model.pt \
  --tokenizer gpt2 \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --test-file data/processed/test.jsonl \
  --checkpoint-dir checkpoints/classifier
```

该命令加载预训练语言模型主干，只训练最后一个 Transformer 块、最终 LayerNorm 和分类头。
最佳权重及分类阈值依据验证集确定，测试集只用于最终评估。结果保存为
`best_classifier.pt` 和 `classifier_log.jsonl`。这里的 `--tokenizer` 必须与训练语言模型时一致。

```bash
gpt-diy predict \
  --checkpoint checkpoints/classifier/best_classifier.pt \
  --text "This book was thoughtful and well written."
```

预测结果以 JSON 输出，包含预测类别和正类概率。可用 `--input-file` 批量预测，
或用 `--threshold` 覆盖检查点中保存的验证集阈值。

## 实现说明

- `GPTDataset` 把连续 token 切成不重叠的固定长度窗口，输入与目标错开一位，用于下一 token 预测。
- 分类输入在右侧截断、左侧补齐，并通过 attention mask 屏蔽补齐位置；因果注意力 mask
  由 `MultiHeadAttention` 维护。
- 检查点保存模型配置、权重和 tokenizer 名称；读取时使用 `weights_only=True`，不会自动推断或加载
  分词器。将语言模型检查点用于分类时，会替换输出头并加载共享主干权重。

## 项目结构

```text
.
├── src/gpt_diy/
│   ├── __init__.py              # 版本号
│   ├── __main__.py              # python -m gpt_diy 入口
│   ├── cli.py                   # 五个子命令与参数解析
│   ├── config.py                # ModelConfig / TrainingConfig / ClassifierConfig
│   ├── model.py                 # 多头因果注意力、FFN、TransformerBlock、GPTModel
│   ├── datasets.py              # 语言模型窗口与分类 JSONL 数据集
│   ├── tokenization.py          # tokenizer 加载与 padding token 处理
│   ├── preprocess.py            # CSV 清洗与训练/验证/测试集划分
│   ├── training.py              # 语言模型训练、评估、学习率和设备选择
│   ├── classifier.py            # 二分类微调、指标、阈值搜索与预测
│   ├── inference.py             # 温度 / top-k 自回归生成
│   └── checkpoints.py           # 检查点保存、加载与旧格式兼容
├── tests/                       # 离线单元测试与小规模端到端测试
├── .gitignore
├── LICENSE
├── pyproject.toml               # 依赖、打包、Ruff 与脚本入口
└── README.md
```

## 开发与测试

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

测试使用合成数据和 `FakeTokenizer`，在 CPU 上离线运行，不下载模型权重。

## 已知限制

- 这是紧凑的教学实现，不包含 RoPE、FlashAttention、KV cache、混合精度、分布式训练、
  断点续训或量化。生成时每一步都会重新计算上下文，长文本效率较低。
- 分类阈值在验证集上搜索，验证集较小时可能产生乐观偏差；实际效果仍需用独立测试数据验证。

## 许可证与致谢

本项目以 [MIT License](LICENSE) 开源。感谢 [Sebastian Raschka](https://github.com/rasbt)
公开的 [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 教学资源为本项目提供的启发，
以及 Hugging Face `transformers` 提供的 tokenizer 基础设施。使用其他 tokenizer 时，
请遵守其各自的许可证。

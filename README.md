# 🧠 Mini-GPT — 从零实现一个 GPT 模型

> A minimal GPT (Generative Pre-trained Transformer) implementation from scratch using PyTorch.

## 📖 项目简介

本项目**从零开始**实现了一个完整的 GPT（Generative Pre-trained Transformer）语言模型，不依赖任何高层框架，全部使用 PyTorch 底层 API 手写。

通过这个项目，你可以深入理解：
- 🔑 **Multi-Head Self-Attention** 的实现细节
- 🎭 **Causal Masking** 如何实现自回归生成
- 🧱 **Transformer Block** 的 Pre-LN 架构
- 📐 **Sinusoidal Positional Encoding** 的数学原理
- 🎯 **Next-Token Prediction** 训练范式
- ✍️ **Autoregressive Generation** 的采样过程

## 🏗️ 模型架构

```mermaid
graph TB
    A["Input Tokens<br/>(batch, seq_len)"] --> B["Token Embedding<br/>nn.Embedding"]
    B --> C["× √d_model"]
    C --> D["+ Positional Encoding<br/>(sinusoidal)"]

    D --> E["Transformer Block × N"]

    subgraph TB1 ["Transformer Block (Pre-LN)"]
        direction TB
        F["LayerNorm"] --> G["Multi-Head Attention<br/>(with causal mask)"]
        G --> H["+ Residual"]
        H --> I["LayerNorm"]
        I --> J["Feed-Forward Network<br/>Linear → ReLU → Linear"]
        J --> K["+ Residual"]
    end

    E --> L["Final LayerNorm"]
    L --> M["Linear Head<br/>(d_model → vocab_size)"]
    M --> N["Logits<br/>(batch, seq_len, vocab_size)"]
```

## 📊 参数量分析

本 demo 使用的默认配置（`d_model=64, num_heads=4, d_ff=256, num_layers=3`）：

| 模块 | 计算 | 参数量 |
|------|------|--------|
| Token Embedding | vocab_size × d_model | 1,152 |
| Multi-Head Attention × 3 | 4 × d_model² × 3 | 49,152 |
| Feed-Forward Network × 3 | (d_model × d_ff + d_ff + d_ff × d_model + d_model) × 3 | 99,384 |
| LayerNorm × 8 | d_model × 2 × 8 | 1,024 |
| Output Head | d_model × vocab_size | 1,152 |
| **总计** | | **≈ 151K** |

> 💡 完整的 GPT-2 Small 有 ~124M 参数，本项目的迷你版本只有 ~150K，结构完全一致。

## 📁 项目结构

```
mini-gpt/
├── README.md              # 项目说明
├── requirements.txt       # Python 依赖（仅需 PyTorch）
├── .gitignore             # Git 忽略规则
├── config.py              # 超参数配置（dataclass）
├── model.py               # 模型定义（Attention → Block → GPT）
├── tokenizer.py           # 字符级分词器
├── dataset.py             # 数据集和批处理
├── train.py               # 训练脚本（支持命令行参数）
└── generate.py            # 文本生成脚本
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 使用默认参数训练
python train.py

# 自定义参数
python train.py --num_steps 1000 --d_model 128 --num_layers 4
```

### 3. 生成文本

```bash
# 训练完成后会自动演示生成
# 也可以单独运行生成脚本
python generate.py --prompt "hello" --max_tokens 100
```

## 📝 示例输出

```
Using device: mps
Tokenizer: CharTokenizer(vocab_size=18, chars=' ,.adeghilmnoprstw')
Dataset: 1950 tokens, seq_len=32
Model parameters: 151,616

Training for 500 steps...
----------------------------------------
Step    0 | Loss = 3.2787
Step  100 | Loss = 1.1782
Step  200 | Loss = 0.5330
Step  300 | Loss = 0.2657
Step  400 | Loss = 0.1304
----------------------------------------
Final loss: 0.1304
Model saved to checkpoints/mini_gpt.pth

--- Generation Demo ---
Prompt:    'hello'
Generated: 'hello world, this is a mini gpt model. hello world, this'
```

## 🔑 核心模块说明

### model.py — 模型架构

| 类 | 说明 |
|------|------|
| `MultiHeadAttention` | 多头自注意力，使用因果掩码禁止关注未来 token |
| `TransformerBlock` | Pre-LN 结构的 Transformer 块（LayerNorm → Attention → Residual → LayerNorm → FFN → Residual） |
| `PositionalEncoding` | 正弦/余弦位置编码，为模型提供位置信息 |
| `MiniGPT` | 完整 GPT 模型，支持训练（forward）和生成（generate） |

### tokenizer.py — 字符级分词器

将文本中的每个字符映射为一个整数 ID。虽然简单，但能清晰展示分词器的工作原理。

### train.py — 训练脚本

- 自动检测最佳设备（CUDA > MPS > CPU）
- 支持通过命令行参数调整所有超参数
- 训练结束后自动保存模型并演示生成

## 🔮 扩展方向

- [ ] 支持更大的文本语料（Shakespeare、古诗词等）
- [ ] 实现 BPE 分词器替代字符级分词
- [ ] 添加 Top-K / Top-P 采样策略
- [ ] 实现 KV Cache 加速生成
- [ ] 添加学习率调度器（Cosine Annealing）
- [ ] 支持 Gradient Accumulation
- [ ] 添加 TensorBoard 训练可视化

## 📄 License

MIT License

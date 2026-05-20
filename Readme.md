# GPT-2 Personal Assistant — Built From Scratch

A GPT-2 language model implemented from the ground up in PyTorch, then fine-tuned with **Supervised Fine-Tuning (SFT)** to follow natural-language instructions. The entire transformer architecture — attention, normalization, feed-forward layers, and training loop — is hand-coded without high-level wrappers.

---

## What This Project Demonstrates

| Skill | Evidence |
|---|---|
| Deep understanding of transformer internals | `MultiHeadAttenModule.py`, `gptModule.py` — built from scratch |
| Weight loading from pretrained checkpoints | `gpt_download.py` — loads OpenAI GPT-2 TensorFlow weights into custom PyTorch model |
| Instruction fine-tuning (SFT) | `gpt2-medium355M-sft.pth` — Alpaca-format supervised fine-tuning |
| Inference-time decoding strategies | Temperature scaling + top-k sampling in `generate()` |
| End-to-end ML pipeline | Data loading → tokenization → training loop → evaluation → inference |

---
### link to PTH File:
https://drive.google.com/file/d/1QXiratTSqU68afmjTBDXIA3hZIrrVqNW/view?usp=sharing

## Architecture Overview

### GPT-2 Model Structure
![Transformer Architecture](img/tranformer.png)

```
Input Text
    │
    ▼
┌─────────────────────────────────────┐
│           Token Embedding           │  vocab_size=50,257 → emb_dim=1,024
│         + Positional Embedding      │  context_length=1,024 learned positions
│         + Embedding Dropout         │
└──────────────────┬──────────────────┘
                   │
          ┌────────┴────────┐
          │  Repeated ×24   │  (TransformerBlock)
          │                 │
          │  ┌───────────┐  │
          │  │ LayerNorm │  │  Pre-norm (before attention)
          │  └─────┬─────┘  │
          │        ▼        │
          │  ┌───────────┐  │
          │  │  Multi-   │  │  16 heads, head_dim=64
          │  │   Head    │  │  Causal (triangular) mask
          │  │ Attention │  │  Scaled dot-product
          │  └─────┬─────┘  │
          │        ▼        │
          │   Dropout +     │
          │  Residual Add   │
          │        │        │
          │  ┌───────────┐  │
          │  │ LayerNorm │  │  Pre-norm (before FFN)
          │  └─────┬─────┘  │
          │        ▼        │
          │  ┌───────────┐  │
          │  │   Feed    │  │  Linear(1024 → 4096) → GELU → Linear(4096 → 1024)
          │  │  Forward  │  │
          │  └─────┬─────┘  │
          │        ▼        │
          │   Dropout +     │
          │  Residual Add   │
          └────────┬────────┘
                   │
    ┌──────────────▼──────────────┐
    │        Final LayerNorm      │
    └──────────────┬──────────────┘
                   │
    ┌──────────────▼──────────────┐
    │    Output Head (Linear)     │  emb_dim → vocab_size  (weight-tied)
    └──────────────┬──────────────┘
                   │
                   ▼
             Logits / Next Token
```

### Visual Diagram

![GPT-2 Architecture](img/tranformer.png)

---

## Multi-Head Attention — Deep Dive

Each transformer block's attention mechanism (from [`MultiHeadAttenModule.py`](MultiHeadAttenModule.py)):

```
Input x  [batch, seq_len, d_model]
        │
        ├──── W_Q ────► Queries  [b, seq, d_out]
        ├──── W_K ────► Keys     [b, seq, d_out]
        └──── W_V ────► Values   [b, seq, d_out]
                │
                ▼  reshape + transpose
        [b, num_heads, seq, head_dim]   (16 heads × 64 dims = 1024)
                │
                ▼
        scores = Q @ Kᵀ / √head_dim    ← scaled dot-product
                │
                ▼
        Apply causal mask (upper-triangle = -∞)   ← autoregressive: no future peeking
                │
                ▼
        weights = softmax(scores)
                │
                ▼
        context = weights @ V
                │
                ▼  reshape → [b, seq, d_out]
                │
                ▼
        out_proj (linear)  ← combine all heads
```

**Why causal masking?** Each token can only attend to itself and prior tokens. This is what makes GPT-2 an *autoregressive* language model — it generates text one token at a time, left to right.

---

## Transformer Block — Pre-Layer Norm Design

GPT-2 uses **Pre-LN** (normalize *before* each sub-layer), which is more training-stable than the original "Attention Is All You Need" Post-LN design.

```
x ──► LayerNorm ──► MultiHeadAttention ──► Dropout ──► + ──► (residual out)
│                                                        ▲
└────────────────────────────────────────────────────────┘ (shortcut)

x ──► LayerNorm ──► FeedForward ──► Dropout ──► + ──► (residual out)
│                                                ▲
└────────────────────────────────────────────────┘ (shortcut)
```

Residual connections preserve gradient flow across all 24 layers during backprop.

---

## Instruction Fine-Tuning (SFT) Flow

The model was adapted from a base GPT-2 checkpoint into a personal assistant using Alpaca-style supervised fine-tuning.

```
Pre-trained GPT-2 Medium (355M)
           │
           │  Load weights via gpt_download.py
           │  (TensorFlow ckpt → PyTorch state dict)
           ▼
    Custom GPTModel (PyTorch)
           │
           │  Fine-tune on instruction dataset
           │  with cross-entropy loss over response tokens
           ▼
    gpt2-medium355M-sft.pth  ← saved fine-tuned weights
           │
           │  Load in instruction_finetuned_llm_client_module.py
           ▼
    Inference via Alpaca prompt format:

    ┌──────────────────────────────────────────────────────┐
    │  Below is an instruction that describes a task.      │
    │  Write a response that appropriately completes it.   │
    │                                                      │
    │  ### Instruction:                                    │
    │  Convert 45 kilometers to meters.                    │
    │                                                      │
    │  ### Input:   (optional context)                     │
    │                                                      │
    │  ### Response:                                       │
    │  ► model generates here                              │
    └──────────────────────────────────────────────────────┘
```

---

## Model Specifications

| Parameter | GPT-2 Small | **GPT-2 Medium (used)** | GPT-2 Large | GPT-2 XL |
|---|---|---|---|---|
<<<<<<< HEAD
| GPT-2 Small | 124M | 768 | 12 | 12 |
| GPT-2 Medium | 355M | 1,024 | 24 | 16 |
| GPT-2 Large | 774M | 1,280 | 36 | 20 |
| GPT-2 XL | 1,558M | 1,600 | 48 | 25 |

The classifier is trained on the **GPT-2 Small (124M)** variant.

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/CustomGPT2_SpamClassifier.git
cd CustomGPT2_SpamClassifier
```

### 2. Create and Activate a Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the Fine-Tuned Weights
Download `review_classifier_llm_finetuned_Nov_01.pth` from [my personal Google Drive](https://drive.google.com/file/d/164s6lTnNNZmfsIxnsYZf_qRwZ6GecUl_/view?usp=drive_link) and place it in the project root.

### Run the Classifier
```python
from spam_classifier_module import classify_review_response

spam_example = (
    "You are a winner you have been specially "
    "selected to receive $1000 cash or a $2000 award."
)

legit_example = (
    "Hey, just wanted to check if we're still on "
    "for dinner tonight? Let me know!"
)

print(classify_review_response(spam_example))   # → spam
print(classify_review_response(legit_example))  # → not spam
```

### Notebook Demo
Open `spam_classifier_llm.ipynb` for an interactive walkthrough of loading the model and running live classifications.
=======
| Parameters | 124M | **355M** | 774M | 1558M |
| Layers | 12 | **24** | 36 | 48 |
| Attention Heads | 12 | **16** | 20 | 25 |
| Embedding Dim | 768 | **1,024** | 1,280 | 1,600 |
| Context Length | 1,024 | **1,024** | 1,024 | 1,024 |
| Vocabulary Size | 50,257 | **50,257** | 50,257 | 50,257 |
>>>>>>> 4941312 (first commit)

---

## Project Structure

```
CustomGPT2_PersonalAssistant/
│
├── MultiHeadAttenModule.py          # Causal multi-head self-attention
├── gptModule.py                     # Full GPT-2 model + training utilities
│   ├── LayerNorm                    # Custom layer normalization
│   ├── GELU                         # Gaussian Error Linear Unit activation
│   ├── FeedForward                  # 2-layer FFN with 4× expansion
│   ├── TransformerBlock             # Single transformer block (attn + FFN)
│   ├── GPTModel                     # Full model (embeddings + N blocks + head)
│   ├── generate()                   # Decoding: temperature + top-k sampling
│   └── train_model_simple()         # Training loop with loss tracking
│
├── gpt_download.py                  # Download & convert OpenAI TF weights → PyTorch
├── previous_chapters.py             # Data pipeline: tokenizer, sliding-window dataset
├── instruction_finetuned_llm_client_module.py  # Load SFT model, format prompts, run inference
├── prompt_llm_client.ipynb          # Interactive notebook — query the assistant
│
├── gpt2-medium355M-sft.pth          # Fine-tuned model weights (355M params)
└── img/
    └── tranformer.png               # Architecture diagram
```

---

## Decoding Strategies

The `generate()` function in `gptModule.py` supports three modes:

| Mode | How | Use Case |
|---|---|---|
| Greedy | `argmax` over logits | Deterministic, most likely token |
| Temperature | Divide logits by `T` before softmax | `T < 1` → sharper, `T > 1` → more random |
| Top-k | Keep only top-k logits, zero the rest | Controls diversity while avoiding low-probability noise |

---

## Quickstart

```bash
# Install dependencies
pip install torch tiktoken requests numpy tqdm tensorflow

# Run the assistant notebook
jupyter notebook prompt_llm_client.ipynb
```

Or use the Python module directly:

```python
from instruction_finetuned_llm_client_module import generate_response

entry = {
    "instruction": "Explain what gradient descent is in one sentence.",
    "input": "",
    "output": ""   # ground truth (optional, for comparison)
}

generate_response(entry)
```

**Example output:**
```
### Instruction:
Rewrite this sentence to start with 'Although':
Despite the rain, they went for a walk.

Model response:
>> Although the rain was very heavy, they went for a walk.
```

---

## Tech Stack

- **PyTorch** — model definition, training loop, inference
- **tiktoken** — OpenAI BPE tokenizer (GPT-2 vocabulary)
- **TensorFlow** — loading original OpenAI GPT-2 checkpoint weights
- **NumPy** — weight conversion and array manipulation
- **Jupyter** — interactive inference notebook

---

## Key Design Decisions

**Why build from scratch instead of using HuggingFace?**
The goal was a deep, demonstrable understanding of every component: how attention scores are computed, why residual connections matter, how pre-norm differs from post-norm, and how pretrained TensorFlow weights map to a custom PyTorch architecture.

**Why GPT-2 Medium (355M)?**
It's large enough to produce coherent instruction-following responses but small enough to run locally on Apple Silicon (MPS) without a GPU cluster.

**Why SFT over pure prompting?**
Supervised fine-tuning teaches the model the Alpaca response format and improves instruction-following behavior compared to zero-shot prompting the base model.

---

## References

- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2 paper, OpenAI 2019)
- Vaswani et al., *Attention Is All You Need* (original Transformer, NeurIPS 2017)
- Raschka, *Build a Large Language Model From Scratch* (Manning, 2024) — architectural reference

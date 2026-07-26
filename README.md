# ⚡ From-Scratch GPT Language Model in PyTorch

A lightweight, fully functional Generative Pre-trained Transformer (GPT) language model built from the ground up using PyTorch. This project implements the core architectural advancements of modern Large Language Models (LLMs)—including multi-head self-attention, pre-norm residual connections, and positional embeddings—to perform autoregressive character-level text generation.

Trained on the classic **TinyShakespeare** dataset, this model learns the structure, cadence, and vocabulary of English from scratch, transforming random character noise into coherent Shakespearean dialogue after just a few thousand training steps.

---

## 🏗️ Architecture & Core Components

This implementation departs from legacy recurrent networks by processing entire sequences in parallel, relying on self-attention mechanisms to capture dependencies across time.

```text
Input Tokens (x) ──> [Token + Position Embeddings]
                             │
                             ▼
                    ┌─────────────────┐
                    │  Pre-Norm Block │ ──(Iterated N times)
                    └─────────────────┘
                             │
                             ▼
                    [Layer Normalization] 
                             │
                             ▼
                     [Language Head] ──> Logits (Vocabulary Predictions)
```

### Key Modules Implemented

| Module | Architectural Role | Key Design Detail |
| :--- | :--- | :--- |
| **`Head`** | Single Self-Attention | Projects inputs into Query, Key, and Value matrices to compute token relationships. |
| **`MultiHeadAttention`** | Parallel Attention | Divides embedding space into parallel heads to specialize in distinct linguistic patterns. |
| **`FeedForward`** | Computation Block | A multi-layer perceptron configured with a **4x feature expansion** and GELU/ReLU activation. |
| **`Block`** | Transformer Block | Implements modern **Pre-Norm** architecture with residual skip connections for stable gradient flow. |
| **`GPTLanguageModel`** | Master Orchestrator | Combines token identity and positional embeddings, manages block stacking, and handles text generation. |

---

## 🧮 Mathematical Foundation

At the heart of the model is the **Scaled Dot-Product Attention** mechanism. To prevent gradient vanishing during backpropagation when scaling up embedding dimensions, attention scores are normalized by the square root of the head size ($d_k$):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

To preserve temporal sequence order without relying on sequential CPU processing, token embeddings and positional embeddings are fused using vector addition prior to entering the attention layers:

$$\mathbf{X}_{\text{input}} = \text{Embedding}_{\text{token}}(\text{idx}) + \text{Embedding}_{\text{pos}}(\text{time})$$

---

## ⚙️ Hyperparameters & Configuration

The model is configured with the following default architectural specs, balanced to run efficiently on standard consumer GPUs or Apple Silicon (M-series) hardware:

*   **Batch Size:** `32` (Parallel sequences evaluated per forward pass)
*   **Block Size (Context Window):** `64` tokens
*   **Embedding Dimension (`n_embd`):** `384` features
*   **Attention Heads (`n_head`):** `6` parallel heads (`head_size = 64`)
*   **Transformer Layers (`n_layer`):** `6` sequential blocks
*   **Dropout Rate:** `0.2` (Applied across attention weights and residual pathways)
*   **Learning Rate:** `3e-3` via AdamW optimizer

---

## 🚀 Quickstart & Training

### 1. Prerequisites
Ensure you have Python 3.8+ and PyTorch installed:

```bash
pip install torch
```

### 2. Run the Training Loop
The training script automatically downloads the TinyShakespeare dataset, builds the character-level vocabulary, initializes the model weights, and begins optimization:

```bash
python train_gpt.py
```

### 3. Expected Training Progression
*   **Step 0 (Initialization):** Loss starts around `4.17` (the theoretical baseline for random guessing across a 65-character alphabet: $\ln(65)$).
*   **Step 500:** The model learns basic word boundaries and frequent letter pairings (e.g., `"th"`, `"and"`).
*   **Step 3000 (Convergence):** Validation loss drops significantly, and the generation engine produces structured Shakespearean prose, complete with speaker tags and newline formatting.

---

## 📜 Sample Output

After ~3,000 optimization steps, the autoregressive `.generate()` loop produces output similar to:

```text
GLOUCESTER:
What, will the King come to the court today?
I have a mind to speak with him of peace.

EDWARD:
He is departed, sir, to London town,
And left us here to guard the southern gate:
Therefore be patient till his safe return.
```

---

## 🧠 Acknowledgments & References
*   **Attention Is All You Need** *(Vaswani et al., 2017)* — The foundational paper introducing the Transformer architecture.
*   **nanoGPT & char-rnn** *(Andrej Karpathy)* — For pedagogical inspiration regarding minimalist, readable PyTorch implementations of language models.
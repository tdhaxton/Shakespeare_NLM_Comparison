# Shakespeare-NLM-Comparison
Comparing four neural language model architectures (Bigram, Conv1D, GRU, Transformer) for character-level text generation on the Tiny Shakespeare dataset.  

## Overview

This project implements and compares four models for next-token (character-level) prediction, following the sequence-modeling approach from *Deep Learning with Python* (Chollet & Watson, 3rd ed., Chapters 13–16):

| Notebook | Architecture | Training Time | Train Acc | Val Acc | Test Acc |
|---|---|---|---|---|---|
| `Bigram_sequencer` | Bigram | 416.63s | 0.2783 | 0.2591 | 0.2591 |
| `Conv1D_Model` | 1D Convolutional | 26.94s | 0.3874 | 0.3650 | 0.3520 |
| `Recurrent_Model_w_GRU` | Recurrent (GRU) | 77.62s | 0.5835 | 0.5461 | 0.5032 |
| `Transformer_Model` | Transformer (Decoder) | 4425.84s | 0.8891 | 0.9753 | 0.9753 |

---

## Dataset

**Tiny Shakespeare** — a single text file (~1MB) containing concatenated works of William Shakespeare, commonly used as a character-level language modeling benchmark.

- **Source:** [karpathy/char-rnn](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
- **Split:** 80% train / 10% validation / 10% test
- **Tokenization:** Character-level (67 unique characters)
- **Sequence length:** 1 (bigram) or 100 (all other models)
- **Batch size:** 64, shuffled with a 10,000-sample buffer, prefetched for performance
- **Standardization:** None — capitalization and punctuation are preserved intentionally

---

## Model Architectures

### Bigram (`Bigram_sequencer.ipynb`)
The simplest baseline. Each character is predicted solely from the preceding character.
- Input shape: `(1,)`
- Embedding layer: 67-dim input → 67-dim output (4,489 params)
- Dense output: 67 neurons, softmax activation
- **Total parameters:** 9,045
- Optimizer: Adam | Loss: Sparse Categorical Crossentropy
- Early stopping with patience of 3

### 1D Convolutional (`Conv1D_Model.ipynb`)
Applies convolutional filters over character sequences to capture local n-gram patterns.
- Input shape: `(100,)`
- Embedding layer: 67-dim (4,489 params)
- Three Conv1D layers: 8 filters each, kernel sizes 24 → 12 → 6
  - MaxPooling removed to preserve sequence length
  - Causal padding to prevent access to future tokens
- Dense output: 67 neurons, softmax activation
- Trained for up to 100 epochs with early stopping (patience 3)

### Recurrent / GRU (`Recurrent_Model_w_GRU.ipynb`)
Uses a Gated Recurrent Unit to capture sequential dependencies across longer contexts.
- Input shape: `(100,)`
- Embedding layer: 67-dim
- GRU layer: 256-dimensional hidden state (249,600 params)
- Dropout layer for regularization
- Dense output: 67 neurons, softmax activation
- Trained for up to 100 epochs with early stopping (patience 3)

### Transformer Decoder (`Transformer_Model.ipynb`)
A decoder-only transformer, the most capable model in this comparison.
- Input shape: `(100,)`
- Positional Embedding layer (learns both token and position embeddings)
- Layer Normalization
- 8 stacked Transformer Decoder blocks, each with:
  - Multi-head self-attention
  - Two feed-forward layers (ReLU activation)
  - Two dropout layers
  - Residual connections + Layer Normalization
- Warm-up learning rate schedule (rate: 0.0002)
- Loss: Sparse Categorical Crossentropy | Metric: Accuracy
- Trained for up to 1,000 epochs with early stopping (patience 7)

---

## Sample Output

All models were prompted with `KING RICHARD III:` and generated 200 characters.

**Bigram:**
```
KING RICHARD III the the the the the the the the the the the the the the ...
```

**Conv1D:**
```
KING RICHARD III: And the the ther the the the the the the the the the ...
```

**GRU (Recurrent):**
```
KING RICHARD III:
She was the father of the heavens with him.
KING RICHARD III:
Stay and the streets of the state of the commonself
That thou hast so strike the strength and soul to see ...
```

**Transformer:**
```
KING RICHARD III:
Some prison for Clarence, at this I say,
Nor I then the gods be not to see them about.
Nurse:
He'll tell me, truly: I dare not say then thee, to the
tribunes of the meal of men, to the affliction
and the love of Clarence was becomed in the proof? ...
```

---

## Repository Structure

```
shakespeare-nlm-comparison/  
├── notebooks/  
│   ├── Bigram_sequencer.ipynb  
│   ├── Conv1D_Model.ipynb  
│   ├── Recurrent_Model_w_GRU.ipynb  
│   └── Transformer_Model.ipynb  
├── final_project_haxton.pdf  
└── README.md  
```

---

## Requirements

```
tensorflow >= 2.x
keras
numpy
matplotlib
jupyter
```

Install dependencies:
```bash
pip install tensorflow numpy matplotlib jupyter
```

---

## Usage

1. Clone the repo and navigate to the project directory.
2. Download the dataset (or let the notebook fetch it automatically):
   ```bash
   wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
   ```
3. Open and run any notebook:
   ```bash
   jupyter notebook
   ```
4. Notebooks are self-contained — each handles its own data loading, preprocessing, training, and text generation.

---

## Results & Discussion

The transformer model achieved the highest accuracy (97.53% test) and produced the most coherent output, correctly modeling structural patterns like character names, stage directions, and suffix usage (e.g., *"was becomed"*). The GRU model produced recognizable English with reasonable word flow at a fraction of the training time (~78 seconds vs. ~74 minutes). The bigram and Conv1D models both collapsed to looping high-frequency tokens (*"the the the..."*), reflecting their limited context windows.

Key takeaways:
- **Context length matters** — models with longer sequence context produced dramatically better output
- **Architecture complexity scales with quality** — but so does training time
- **Hyperparameter sensitivity** — the GRU model used a 256-dim hidden state vs. the textbook's 1024; future work could explore the performance gap from that choice alone

---

## References

Chollet, François, and Matthew Watson. *Deep Learning with Python*, 3rd ed. Manning Publications, 2025.

Karpathy, Andrej. [char-rnn](https://github.com/karpathy/char-rnn) — source of the Tiny Shakespeare dataset.

---

## Author

**Timothy Haxton**  
MS Computer Science, Summa Cum Laude — Midwestern State University, May 2026  
[linkedin.com/in/tim-haxton](https://linkedin.com/in/tim-haxton) | [github.com/tdhaxton](https://github.com/tdhaxton)

# Sequential Recommendation with Transformer-based User Modeling

A PyTorch implementation of **SASRec+**, a Transformer-based sequential recommendation model with gated side-information fusion, benchmarked against standard baselines on the Amazon Beauty dataset.

<p align="center">

<img src="plots/model_comparison.png" width="90%"/>

</p>

## Architecture

**SASRec+** extends [SASRec](https://arxiv.org/abs/1808.09781) (Kang & McAuley, ICDM 2018) by incorporating item category embeddings and temporal positional encodings through learned gating mechanisms:

```         
Input Sequence:  [item₁, item₂, ..., itemₜ]
                       │
              ┌────────┼────────┐
              ▼        ▼        ▼
         Item Emb   Cat Emb  Time Proj
              │        │        │
              └──┬─────┘        │
           Gated Fusion         │
                 └──────┬───────┘
                  Gated Fusion
                        │
                   + Pos Emb
                        │
                ┌───────┴───────┐
                │  Causal MHA   │ ×L layers
                │  + FFN + LN   │
                └───────┬───────┘
                        │
                  Last Position
                        │
                   dot product
                        │
                  Item Scores → Top-K
```

**Gated Fusion** learns to dynamically weight side information:

```         
gate = σ(W_g · [main ∥ side])
output = main + gate ⊙ W_t(side)
```

## Models

| Model       | Description                                          |
|-------------|------------------------------------------------------|
| **SASRec+** | SASRec with gated category + temporal fusion (ours)  |
| **SASRec**  | Causal self-attention over item sequences            |
| **GRU4Rec** | GRU-based session recommendation                     |
| **BPR-MF**  | Bayesian Personalized Ranking + Matrix Factorization |

## Dataset

**Amazon Reviews 2014 — Beauty (5-core)**

Each user and item has at least 5 interactions. We use the standard leave-one-out evaluation protocol: last interaction for test, second-to-last for validation, rest for training.

## Quick Start

### 1. Install

``` bash
git clone https://github.com/OwenWang19/sequential-recommendation.git
cd sequential-recommendation
pip install -r requirements.txt
```

### 2. Run Full Pipeline

``` bash
bash run.sh all
```

This will: download data → preprocess → run ablation studies → generate plots.

### 3. Or Run Step by Step

``` bash
# Download & preprocess
python src/data_preprocessing.py

# Train a single model
python src/train.py --model sasrec_plus --epochs 50 --embed_dim 64

# Run all ablation experiments
python src/run_ablation.py

# Generate plots
python src/visualize.py
```

### Key Arguments

| Argument | Default | Description |
|----|----|----|
| `--model` | `sasrec_plus` | Model: `sasrec_plus`, `sasrec`, `gru4rec`, `bprmf` |
| `--embed_dim` | `64` | Embedding dimension |
| `--num_heads` | `2` | Attention heads (SASRec/SASRec+ only) |
| `--num_layers` | `2` | Transformer/GRU layers |
| `--max_seq_len` | `50` | Maximum sequence length |
| `--epochs` | `100` | Max training epochs |
| `--batch_size` | `256` | Batch size |
| `--lr` | `1e-3` | Learning rate |
| `--patience` | `10` | Early stopping patience |

## Results

### Model Comparison

<p align="center">

<img src="plots/results_table.png" width="80%"/>

</p>

### Training Curves

<p align="center">

<img src="plots/training_curves.png" width="90%"/>

</p>

### Ablation: Sequence Length

<p align="center">

<img src="plots/seqlen_ablation.png" width="60%"/>

</p>

### Ablation: Attention Heads

<p align="center">

<img src="plots/heads_ablation.png" width="60%"/>

</p>

## Project Structure

```         
sequential-recommendation/
├── src/
│   ├── data_preprocessing.py   # Download & preprocess Amazon Reviews
│   ├── dataset.py              # PyTorch Dataset with negative sampling
│   ├── models.py               # SASRec+, SASRec, GRU4Rec, BPR-MF
│   ├── train.py                # Training & evaluation pipeline
│   ├── run_ablation.py         # Ablation experiment runner
│   └── visualize.py            # Plot generation
├── run.sh                      # One-click full pipeline
├── upload.sh                   # GitHub upload helper
├── requirements.txt
└── README.md
```

## Evaluation Protocol

-   **Leave-one-out**: last item = test, second-to-last = validation
-   **Ranking**: score target against 99 random negatives per user
-   **Metrics**: [HR\@K](mailto:HR@K){.email} (hit rate), [NDCG\@K](mailto:NDCG@K){.email} (ranking quality), [Recall\@K](mailto:Recall@K){.email}

## References

-   Kang, W. & McAuley, J. (2018). [Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781). ICDM.
-   Hidasi, B. et al. (2016). [Session-based Recommendations with RNNs](https://arxiv.org/abs/1511.06939). ICLR.
-   Rendle, S. et al. (2009). [BPR: Bayesian Personalized Ranking](https://arxiv.org/abs/2002.02126). UAI.

## License

MIT

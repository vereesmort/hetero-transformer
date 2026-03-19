# Bio-DECAGON HGT

Heterogeneous Graph Transformer for drug combination side effect (polypharmacy) prediction.

## Overview

This project extends the original [DECAGON](https://academic.oup.com/bioinformatics/article/34/13/i457/5045770) paper with a more expressive encoder:

| Component | DECAGON (2018) | This work |
|---|---|---|
| Encoder | Relational GCN | **Heterogeneous Graph Transformer (HGT)** |
| Drug features | Random init | **Mono side effect BoW** (no leakage) |
| Protein-mediated signal | Implicit via GCN | **Explicit D→P→D metapath** |
| Decoder | Per-SE bilinear | Same (per-SE diagonal bilinear) |

## Data

Four CSV files from the DECAGON dataset:

| File | Description |
|---|---|
| `bio-decagon-mono.csv` | Individual drug side effects (STITCH, SE ID, SE name) |
| `bio-decagon-ppi.csv` | Protein-protein interactions (Gene 1, Gene 2) |
| `bio-decagon-targets.csv` | Drug-protein targets (STITCH, Gene) |
| `bio-decagon-combo.csv` | Drug combination side effects — **not uploaded here, provide separately** |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py \
    --mono   data/bio-decagon-mono.csv \
    --ppi    data/bio-decagon-ppi.csv \
    --targets data/bio-decagon-targets.csv \
    --combo  data/bio-decagon-combo.csv
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--hidden_dim` | 128 | Node embedding dimension |
| `--layers` | 2 | Number of HGT layers |
| `--heads` | 4 | Number of attention heads |
| `--no_metapath` | False | Disable D→P→D aggregation |
| `--epochs` | 100 | Max training epochs |
| `--batch_size` | 4096 | Triplets per batch |
| `--lr` | 1e-3 | Learning rate |
| `--pos_weight` | 5.0 | BCE positive class weight |
| `--neg_ratio` | 1.0 | Negatives per positive |
| `--hard_neg_ratio` | 0.5 | Fraction of negatives that share a protein target |
| `--min_se_freq` | 500 | Min combo occurrences to include a SE |

## Model architecture

```
Drug nodes  ──────────────────────────────────────┐
  Features: L2-normed bag-of-mono-SEs              │
  Dim: ~10,184 (mono SE vocab)                     │
                                                   │
Protein nodes ────────────────────────────────┐   │
  Features: log-degree, drug-target degree    │   │
  Dim: 4                                      │   │
                                              ▼   ▼
                                     ┌──────────────────────┐
                                     │  Input projection     │
                                     │  (Linear + GELU + LN) │
                                     └──────────┬───────────┘
                                                │  hidden_dim = 128
                                                ▼
                                     ┌──────────────────────┐
                                     │  HGT Layer × 2        │
                                     │  - drug→protein        │
                                     │  - protein→protein     │
                                     │  - protein→drug        │
                                     │  Type-aware attn       │
                                     └──────────┬───────────┘
                                                │
                                                ▼
                                     ┌──────────────────────┐
                                     │  D→P→D Metapath       │
                                     │  (shared-target signal)│
                                     └──────────┬───────────┘
                                                │
                              ┌─────────────────┘
                              │  h_u, h_v  (drug pair)
                              ▼
                     ┌─────────────────────┐
                     │  Bilinear decoder    │
                     │  h_u · R_r · h_v    │
                     │  (diagonal R_r /SE) │
                     └──────────┬──────────┘
                                │
                                ▼
                     score ∈ ℝ  (logit, BCE loss)
                     964 binary classifiers (one per SE)
```

## Evaluation

Primary metric (as in DECAGON): **macro-averaged AUROC** across 964 side effects.

- Also reports: Average Precision (AP), F1@0.5
- Splits: stratified by drug-pair (not SE) to avoid memorisation
- Negatives: 50% random, 50% hard (drug pairs sharing ≥1 protein target)

## Graph statistics

| Entity | Count |
|---|---|
| Drug nodes | 639 |
| Protein nodes | 19,081 |
| Drug→Protein edges | 18,690 |
| Protein→Protein edges | 715,612 |
| Combo SEs (≥500 pairs) | 964 |
| Combo drug pairs (total) | ~4.6M |

## Biological novelty rationale

**HGT vs relational-GCN**: DECAGON uses relation-specific weight matrices in a GCN
framework, treating all node-to-node messages uniformly within an edge type. HGT
introduces *type-conditioned attention*, computing per-edge attention scores that
depend on both source and destination node types. This is more biologically meaningful
because drug-to-drug-via-protein messages are fundamentally different from
protein-to-protein messages.

**Metapath D→P→D**: Drugs that share protein targets have overlapping mechanisms of
action. DECAGON captures this only implicitly through GCN message passing. The explicit
metapath aggregation adds a dedicated signal for pharmacological similarity through
shared targets, which the HGT layers may not fully propagate in only 2 hops.

**Mono SE features**: The original DECAGON uses random initialisation for drug embeddings.
Using mono side effects (individual drug side effects, after removing combo leakage) as
input features seeds the embeddings with known pharmacological properties.

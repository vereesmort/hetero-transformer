# Mono SE Encoding Ablation

Tests whether encoding individual (mono) drug side effects as **heterogeneous
graph nodes** outperforms encoding the same information as **flat feature
vectors**, when evaluated with degree-debiased AUROC.

## Research question

> Does the graph topology of phenotype co-occurrence carry signal that a flat
> feature vector cannot replicate — even when both encode identical information?

## Three variants

| Variant | Code name | How mono SEs are encoded |
|---|---|---|
| Option 3 | `graph_se` | Nodes in the heterogeneous graph. Drug↔SE message passing during GNN propagation. |
| Option 1 | `embed_se` | Learnable embedding table. Drug's SE signal = mean of SE embeddings (Deep Sets), concatenated post-GNN. |
| Option 2 | `feature_se` | Sparse binary vector → linear projection, concatenated post-GNN. |

Options 1 and 2 carry the **same information** as Option 3 but without graph
structure. If `graph_se` outperforms the others on degree-debiased AUROC, this
is direct evidence that structural mediation does work flat features cannot.

## Files

```
gnn_core.py          Core GNN utilities: forward pass, decoder, activations, norm_adj
preprocess.py        One-time data preparation: builds adjacencies, labels, features
ablation_mono_se.py  Training loop, evaluation, results output, optional figure
```

## Setup

```bash
pip install numpy pandas scipy scikit-learn networkx matplotlib
```

No PyTorch or deep-learning framework required.

## Data

Download the DECAGON dataset from http://snap.stanford.edu/decagon/:

- `bio-decagon-targets.csv`   — drug–protein interactions
- `bio-decagon-ppi.csv`       — protein–protein interactions
- `bio-decagon-mono.csv`      — individual drug side effects
- `bio-decagon-combo.csv`     — polypharmacy side effects (may be split across files)

## Usage

### Step 1 — preprocess (run once)

```bash
python preprocess.py \
    --targets bio-decagon-targets.csv \
    --ppi     bio-decagon-ppi.csv \
    --mono    bio-decagon-mono.csv \
    --combo   "combo*.csv" \
    --cache   ./cache
```

This saves derived artefacts to `./cache/`:
- Sparse adjacency matrices (`.npz`)
- Node feature arrays (`.npy`)
- Drug-pair label matrices (`.npy`)
- Protein centrality features (`.npy`)

Preprocessing takes ~2–3 minutes (dominated by NetworkX clustering coefficients).

### Step 2 — run ablation

```bash
python ablation_mono_se.py --cache ./cache
```

Default settings match the paper results: `dim=32`, `rank_k=4`, `epochs=20`,
`folds=3`, `n_se=10`. Full run takes ~1–2 minutes.

Results are written to `./cache/ablation_results.json` and a figure to
`./cache/ablation_figure.png`.

### Custom hyperparameters

```bash
python ablation_mono_se.py \
    --cache   ./cache \
    --dim     64 \
    --rank-k  8 \
    --epochs  30 \
    --folds   5 \
    --n-se    50 \
    --seed    0
```

### Reproduce paper numbers exactly

```bash
python ablation_mono_se.py \
    --cache    ./cache \
    --dim      32 \
    --rank-k   4 \
    --epochs   20 \
    --folds    3 \
    --n-se     10 \
    --lr       0.03 \
    --lr-decay 0.90 \
    --spsa-eps 0.04 \
    --seed     42
```

## Expected output

```
=== Graph SE nodes (Option 3) ===
  Fold 1: std=0.6421  deb=0.6495  (2s)
  Fold 2: std=0.7936  deb=0.7648  (2s)
  Fold 3: std=0.6963  deb=0.7428  (2s)
  Mean  std=0.7107±0.0362  deb=0.7190±0.0289  gap=-0.0083

=== SE embed Deep Sets (Option 1) ===
  Fold 1: std=0.4900  deb=0.4608  (2s)
  ...
  Mean  std=0.4948±0.0093  deb=0.5212±0.0430  gap=-0.0264

=== SE sparse linear (Option 2) ===
  ...
  Mean  std=0.5540±0.0303  deb=0.5460±0.0231  gap=+0.0081

FINAL RESULTS
------------------------------------------------------------
Graph SE nodes (Option 3)            0.7190±0.0289    0.7107±0.0362    -0.0083
SE embed Deep Sets (Option 1)        0.5212±0.0430    0.4948±0.0093    -0.0264
SE sparse linear (Option 2)          0.5460±0.0231    0.5540±0.0303    +0.0081

Best on debiased AUROC: Graph SE nodes (Option 3)
  Δ vs Option 1 (embed):  +0.197
  Δ vs Option 2 (linear): +0.173
  → Graph topology carries signal beyond information content.
```

## Architecture

### Encoder — 2-layer degree-normalised HeteroGNN

```
Input projections:
    H_p  = tanh( prot_feat @ Wp0 )                     # protein centrality → dim
    H_d  = tanh( mean_pool(H_p, targets) @ Wd0 )       # Deep Sets drug init
    H_m  = tanh( mono_feat @ Wm0 )                     # mono SE init  [graph_se]

Layer 1:
    H_d1 = tanh( H_d + A_dp · (H_p Wdp1)  [+ A_dm · (H_m Wdm1)] )
    H_m1 = tanh( H_m + A_md · (H_d Wmd1) )            # [graph_se only]
    H_p1 = tanh( H_p + A_pd · (H_d Wdp1) + A_pp · (H_p Wpp1) )

Layer 2: same structure.  2 layers → covers motif C (2-hop PPI).

Drug output:
    graph_se  : concat( H_d_L2,  mean_pool(H_m_L2,  A_dm) )
    embed_se  : concat( H_d_L2,  mean_pool(SE_emb,  A_dm) )
    feature_se: concat( H_d_L2,  tanh(mono_binary @ Wf)   )
```

All adjacencies are symmetric degree-normalised: `A[i,j] / sqrt(d_i · d_j)`.
This is the explicit fix for the degree confound identified in prior motif
analysis — high-degree hub drugs do not automatically dominate aggregation.

### Decoder — factored bilinear

```
score(i, j, r) = h_i^T  W_r  h_j

W_r = diag(D_r)  +  U_r^T V_r           (rank-k factorisation)

Parameters per side effect r: d + 2kd  instead of  d²
```

### Optimisation

- Decoder parameters `(D_r, U_r, V_r)`: analytic gradients, SGD with exponential
  LR decay.
- Encoder weight `Wdp1`: one-step SPSA per mini-batch (NumPy-compatible encoder
  update; noisy but unbiased).
- Negative sampling: degree-matched — for each positive pair, the negative is
  drawn from the same degree-sum bin, removing the degree confound from training.

## Interpreting results

| Outcome | Interpretation |
|---|---|
| `graph_se` ≫ `embed_se` ≈ `feature_se` on debiased AUROC | Graph topology of phenotype co-occurrence carries signal. Structural mediation works. |
| All variants ≈ equal on debiased AUROC | Information content matters, not topology. Consider richer node features. |
| `graph_se` high std AUROC, low debiased AUROC | Model exploiting degree via SE graph structure. Check negative sampling. |
| All variants near 0.50 debiased | Insufficient training signal at this scale; increase `--n-se` or `--epochs`. |

The degree gap `std_AUROC − debiased_AUROC` measures how much degree confound
each variant exploits. Values close to 0 indicate clean generalisation.

## Citation

If you use this code, please cite the DECAGON paper:
> Zitnik et al., "Modeling polypharmacy side effects with graph convolutional
> networks," *Bioinformatics* 34(13), 2018.

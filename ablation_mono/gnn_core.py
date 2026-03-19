"""
gnn_core.py  —  Heterogeneous GNN core utilities
=================================================
Provides activation functions, degree-normalised adjacency construction,
weight initialisers, and a standalone forward / decode / loss API used by
the ablation runner.

No deep-learning framework required — pure NumPy + SciPy.

Architecture overview
---------------------
2-layer degree-normalised HeteroGNN with three ablation variants for how
individual (mono) drug side effects are encoded:

    graph_se    (Option 3) — mono SE nodes in the heterogeneous graph.
                             Drug embeddings receive messages from SE nodes;
                             SE nodes receive messages from drug nodes.
                             The final drug representation is the GNN output
                             concatenated with the mean-pooled SE node state.

    embed_se    (Option 1) — mono SEs encoded as a learnable embedding table.
                             Each drug's SE representation = mean of its SE
                             embeddings (Deep Sets aggregation). Concatenated
                             to GNN output post-hoc. No SE→drug message passing.

    feature_se  (Option 2) — mono SEs encoded as a sparse binary vector fed
                             through a linear projection. Concatenated to GNN
                             output post-hoc. No SE→drug message passing.

Options 1 and 2 encode identical information to Option 3 but without graph
structure. Comparing debiased AUROC across variants tests whether the topology
of phenotype co-occurrence does work that flat feature vectors cannot.

Decoder
-------
Factored bilinear score for drug pair (i, j) and side effect r:

    score(i, j, r) = h_i^T  W_r  h_j
    W_r = diag(D_r) + U_r V_r^T       (rank-k factorisation, k = RANK_K)

This is cheaper and better-regularised than a full d×d matrix per side effect.

Optimisation
------------
Decoder parameters (D_r, U_r, V_r) receive analytic gradients via SGD.
The primary message-weight Wdp1 (protein→drug, layer 1) receives a one-step
SPSA (simultaneous perturbation stochastic approximation) gradient estimate
per mini-batch — a lightweight encoder update compatible with NumPy-only code.

Dependencies
------------
    numpy >= 1.24
    scipy >= 1.10
    scikit-learn >= 1.2   (StandardScaler only)
"""

import numpy as np
from scipy import sparse


# ── Activations (numerically stable) ─────────────────────────────────────────

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(np.clip(x, -10.0, 10.0))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


# ── Graph utilities ───────────────────────────────────────────────────────────

def norm_adj(
    A: sparse.spmatrix,
    row_deg: np.ndarray,
    col_deg: np.ndarray,
) -> sparse.csr_matrix:
    """
    Return the degree-normalised adjacency matrix.

    Each non-zero entry A[i, j] is divided by sqrt(row_deg[i] * col_deg[j]).
    This is the symmetric normalisation used in GCN / SAGE to prevent hub
    nodes from dominating neighbourhood aggregation — the explicit fix for
    the degree-confound identified in the motif analysis.

    Parameters
    ----------
    A        : sparse binary adjacency matrix (any scipy sparse format).
    row_deg  : degree vector for row nodes, shape (n_rows,).
    col_deg  : degree vector for column nodes, shape (n_cols,).

    Returns
    -------
    Degree-normalised CSR matrix of the same shape as A.
    """
    A_coo = A.astype(np.float32).tocoo()
    r, c, v = A_coo.row, A_coo.col, A_coo.data
    v = v / np.sqrt((row_deg[r] + 1e-10) * (col_deg[c] + 1e-10))
    return sparse.csr_matrix((v, (r, c)), shape=A.shape, dtype=np.float32)


# ── Weight initialisers ───────────────────────────────────────────────────────

def xavier_init(fan_in: int, fan_out: int) -> np.ndarray:
    """
    Xavier / Glorot uniform initialisation.
    Keeps activation variance ~constant across layers for tanh networks.
    """
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)


def he_init(fan_in: int, fan_out: int) -> np.ndarray:
    """He / Kaiming normal initialisation. Preferred for ReLU networks."""
    return (np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)).astype(np.float32)


# ── Forward pass ─────────────────────────────────────────────────────────────

def forward_pass(
    # Input features (set externally, accessed via closure or passed in)
    prot_feat: np.ndarray,      # (n_prots, fp)  — normalised protein centrality features
    mono_feat: np.ndarray,      # (n_mono_se, fm) — mono SE init features
    mono_binary: np.ndarray,    # (n_drugs, n_mono_se) — binary drug×SE matrix

    # Normalised adjacency matrices
    A_dp_n: sparse.csr_matrix,  # drug → protein  (n_drugs, n_prots)
    A_pd_n: sparse.csr_matrix,  # protein → drug  (n_prots, n_drugs)
    A_pp_n: sparse.csr_matrix,  # protein → protein PPI  (n_prots, n_prots)
    A_dm_n: sparse.csr_matrix,  # drug → mono SE  (n_drugs, n_mono_se)
    A_md_n: sparse.csr_matrix,  # mono SE → drug  (n_mono_se, n_drugs)

    # Weight matrices (passed individually for SPSA perturbation compatibility)
    Wp0: np.ndarray,    # protein init projection   (fp, dim)
    Wm0: np.ndarray,    # mono SE init projection   (fm, dim)   [graph_se only]
    Wd0: np.ndarray,    # drug init projection      (dim, dim)
    Wdp1: np.ndarray,   # prot→drug message L1      (dim, dim)
    Wpp1: np.ndarray,   # prot→prot message L1      (dim, dim)
    Wdm1: np.ndarray,   # monoSE→drug message L1    (dim, dim)  [graph_se only]
    Wmd1: np.ndarray,   # drug→monoSE message L1    (dim, dim)  [graph_se only]
    Wdp2: np.ndarray,   # prot→drug message L2      (dim, dim)
    Wpp2: np.ndarray,   # prot→prot message L2      (dim, dim)
    Wdm2: np.ndarray,   # monoSE→drug message L2    (dim, dim)  [graph_se only]

    variant: str,       # 'graph_se' | 'embed_se' | 'feature_se'
    SE_emb: np.ndarray = None,  # (n_mono_se, dim)  [embed_se only]
    Wf: np.ndarray     = None,  # (n_mono_se, dim)  [feature_se only]
) -> np.ndarray:
    """
    Run a 2-layer heterogeneous GNN forward pass.

    Layer structure
    ---------------
    Input projection:
        H_p  = tanh( prot_feat @ Wp0 )               # protein init
        H_d  = tanh( DeepSets(H_p, targets) @ Wd0 )  # drug init via mean-pooled targets
        H_m  = tanh( mono_feat @ Wm0 )               # mono SE init  [graph_se only]

    Layer 1 message aggregation:
        msg_d = A_dp_n @ (H_p @ Wdp1)                # protein → drug
             [+ A_dm_n @ (H_m @ Wdm1)]               # SE → drug  [graph_se only]
        msg_p = A_pd_n @ (H_d @ Wdp1)
              + A_pp_n @ (H_p @ Wpp1)                # drug + PPI → protein
        H_m1  = tanh(H_m + A_md_n @ (H_d @ Wmd1))   # drug → SE  [graph_se only]

    Layer 2 is identical in structure (capturing 2-hop PPI = motif C).

    Final drug representation:
        graph_se   : concat( H_d_layer2,  mean_pooled_H_m_layer2  )
        embed_se   : concat( H_d_layer2,  tanh(mean_pooled_SE_emb) )
        feature_se : concat( H_d_layer2,  tanh(mono_binary @ Wf)  )

    Returns
    -------
    H_drug : np.ndarray, shape (n_drugs, 2*dim)
    """
    # ── Input projections ─────────────────────────────────────────────────────
    H_p = tanh(prot_feat @ Wp0)                                    # (n_prots, dim)
    denom_d = np.array(A_dp_n.sum(1)).flatten()[:, None] + 1e-10
    H_d = tanh((A_dp_n.dot(H_p) / denom_d) @ Wd0)                 # (n_drugs, dim)

    H_m = tanh(mono_feat @ Wm0) if variant == "graph_se" else None  # (n_mono_se, dim)

    # ── Layer 1 ───────────────────────────────────────────────────────────────
    msg_d1 = A_dp_n.dot(H_p @ Wdp1)
    msg_p1 = A_pd_n.dot(H_d @ Wdp1) + A_pp_n.dot(H_p @ Wpp1)

    if variant == "graph_se":
        msg_d1 = msg_d1 + A_dm_n.dot(H_m @ Wdm1)
        H_m1   = tanh(H_m + A_md_n.dot(H_d @ Wmd1))
    else:
        H_m1 = None

    H_d1 = tanh(H_d  + msg_d1)
    H_p1 = tanh(H_p  + msg_p1)

    # ── Layer 2 ───────────────────────────────────────────────────────────────
    msg_d2 = A_dp_n.dot(H_p1 @ Wdp2)
    if variant == "graph_se":
        msg_d2 = msg_d2 + A_dm_n.dot(H_m1 @ Wdm2)
    H_d2 = tanh(H_d1 + msg_d2)

    # ── Variant-specific drug augmentation ────────────────────────────────────
    if variant == "graph_se":
        denom_m = np.array(A_dm_n.sum(1)).flatten()[:, None] + 1e-10
        mono_agg = A_dm_n.dot(H_m1) / denom_m                 # mean-pool SE states
        return np.concatenate([H_d2, mono_agg], axis=1)        # (n_drugs, 2*dim)

    elif variant == "embed_se":
        denom_m = np.array(A_dm_n.sum(1)).flatten()[:, None] + 1e-10
        mono_agg = tanh(A_dm_n.dot(SE_emb) / denom_m)         # mean-pool SE embeds
        return np.concatenate([H_d2, mono_agg], axis=1)

    elif variant == "feature_se":
        mono_proj = tanh(mono_binary @ Wf)                     # linear projection
        return np.concatenate([H_d2, mono_proj], axis=1)

    return H_d2  # fallback: no augmentation


# ── Decoder ───────────────────────────────────────────────────────────────────

def decode_batch(
    H_drug: np.ndarray,     # (n_drugs, drug_dim)
    pi: np.ndarray,         # (B,) drug i indices
    pj: np.ndarray,         # (B,) drug j indices
    D_r: np.ndarray,        # (n_se, drug_dim)   diagonal term
    U_r: np.ndarray,        # (n_se, rank_k, drug_dim) low-rank left factor
    V_r: np.ndarray,        # (n_se, rank_k, drug_dim) low-rank right factor
    si: int,                # side-effect index
) -> np.ndarray:
    """
    Compute factored bilinear scores for a batch of drug pairs.

    score(i, j, r) = h_i · D_r · h_j  +  (h_i U_r^T)(h_j V_r^T)^T summed over rank

    This implements W_r = diag(D_r) + U_r^T V_r without materialising the
    full d×d matrix — O(d + k·d) instead of O(d²) per pair.

    Returns
    -------
    scores : np.ndarray, shape (B,)
    """
    hi = H_drug[pi]                            # (B, drug_dim)
    hj = H_drug[pj]
    diag_score = np.sum(hi * D_r[si] * hj, axis=1)          # (B,)
    lr_score   = np.sum((hi @ U_r[si].T) * (hj @ V_r[si].T), axis=1)  # (B,)
    return diag_score + lr_score


def bce_loss(scores: np.ndarray, labels: np.ndarray) -> float:
    """Binary cross-entropy loss."""
    p = np.clip(sigmoid(scores), 1e-7, 1.0 - 1e-7)
    return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

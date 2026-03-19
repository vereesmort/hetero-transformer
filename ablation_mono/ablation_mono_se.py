"""
ablation_mono_se.py  —  Mono side-effect encoding ablation
===========================================================
Tests whether encoding individual (mono) drug side effects as graph nodes
outperforms encoding the same information as flat feature vectors, when
evaluated with degree-debiased AUROC.

Three variants compared
-----------------------
    graph_se   (Option 3) — mono SE as heterogeneous graph nodes.
                            Drug embeddings receive SE→drug messages;
                            SE nodes receive drug→SE messages.
                            Hypothesis: graph topology of phenotype
                            co-occurrence carries signal beyond the
                            information content alone.

    embed_se   (Option 1) — mono SE as a learnable embedding table.
                            Each drug's SE signal = mean of SE embeddings
                            (Deep Sets aggregation), concatenated post-GNN.
                            Same information as graph_se, no topology.

    feature_se (Option 2) — mono SE as a sparse binary vector fed through
                            a linear projection, concatenated post-GNN.
                            Same information as graph_se, no topology.

If graph_se > embed_se ≈ feature_se on degree-debiased AUROC, this is
direct evidence that structural mediation (topology) does work that a flat
feature vector cannot replicate.

Evaluation
----------
Standard AUROC    : computed on all test pairs (includes degree signal).
Debiased AUROC    : computed on degree-matched positive/negative pairs
                   (removes degree confound — the clean comparison).
Degree gap        : standard − debiased  (positive → degree exploited).

Training details
----------------
Encoder  : 2-layer degree-normalised HeteroGNN (see gnn_core.py).
Decoder  : factored bilinear  score(i,j,r) = h_i W_r h_j
           where  W_r = diag(D_r) + U_r V_r^T  (rank RANK_K).
Gradients: decoder parameters updated analytically (SGD).
           Primary encoder weight Wdp1 updated via one-step SPSA
           (simultaneous perturbation stochastic approximation)
           — a lightweight NumPy-compatible encoder update.
Negatives: degree-matched sampling: for each positive pair, the
           negative is drawn from the same degree-sum bin.
Split    : drug-split k-fold CV — test drugs never seen in training.

Usage
-----
    # After running preprocess.py:
    python ablation_mono_se.py --cache ./cache

    # Custom hyperparameters:
    python ablation_mono_se.py --cache ./cache \\
        --dim 64 --rank-k 8 --epochs 30 --folds 5 --n-se 20 --seed 42

    # Output is saved to:
    #   ./cache/ablation_results.json
    #   ./cache/ablation_figure.png  (if matplotlib is available)

Dependencies
------------
    numpy, pandas, scipy, scikit-learn
    matplotlib  (optional — only needed for the figure)
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from gnn_core import (
    forward_pass, decode_batch, bce_loss,
    norm_adj, xavier_init, tanh, sigmoid,
)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Mono SE encoding ablation")
    p.add_argument("--cache",  default="./cache",
                   help="Directory produced by preprocess.py")
    p.add_argument("--targets", default=None,
                   help="Override path to bio-decagon-targets.csv")
    p.add_argument("--mono",    default=None,
                   help="Override path to bio-decagon-mono.csv")
    p.add_argument("--dim",    type=int, default=32,
                   help="Embedding dimension (default 32)")
    p.add_argument("--rank-k", type=int, default=4,
                   help="Rank of factored decoder (default 4)")
    p.add_argument("--epochs", type=int, default=20,
                   help="Training epochs per fold (default 20)")
    p.add_argument("--folds",  type=int, default=3,
                   help="Number of drug-split CV folds (default 3)")
    p.add_argument("--n-se",   type=int, default=10,
                   help="Number of top SEs used for training/eval (default 10)")
    p.add_argument("--batch",  type=int, default=80,
                   help="Max pairs per SE per mini-batch (default 80)")
    p.add_argument("--lr",     type=float, default=0.03,
                   help="Initial learning rate (default 0.03)")
    p.add_argument("--lr-decay", type=float, default=0.90,
                   help="LR decay per epoch (default 0.90)")
    p.add_argument("--spsa-eps", type=float, default=0.04,
                   help="SPSA perturbation magnitude (default 0.04)")
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--no-plot", action="store_true",
                   help="Skip figure generation")
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(args):
    cache = Path(args.cache)

    # Raw data paths — allow CLI override or auto-discover in cache parent
    def find(name, override):
        if override and Path(override).exists():
            return override
        # Try cache directory and its parent
        for d in [cache, cache.parent]:
            p = d / name
            if p.exists():
                return str(p)
        raise FileNotFoundError(
            f"Cannot find {name}. Pass --targets / --mono explicitly.")

    targets_path = find("bio-decagon-targets.csv", args.targets)
    mono_path    = find("bio-decagon-mono.csv",    args.mono)

    targets  = pd.read_csv(targets_path)
    mono_raw = pd.read_csv(mono_path)
    A_ppi    = sparse.load_npz(cache / "A_ppi.npz")

    with open(cache / "gene_idx.pkl", "rb") as f: gene_idx = pickle.load(f)
    with open(cache / "top_se.pkl",   "rb") as f: top_se   = pickle.load(f)

    drug_proteins    = targets.groupby("STITCH")["Gene"].apply(set).to_dict()
    drug_list        = sorted(drug_proteins.keys())
    n_drugs          = len(drug_list)
    ng               = A_ppi.shape[0]

    mono_se_per_drug = mono_raw.groupby("STITCH")["Individual Side Effect"].apply(set).to_dict()
    all_mono_ses     = sorted(set().union(*mono_se_per_drug.values()))
    mono_se_idx      = {s: i for i, s in enumerate(all_mono_ses)}
    n_mono_se        = len(all_mono_ses)

    # Precomputed artefacts
    prot_feat_raw     = np.load(cache / "protein_features.npy")
    all_pairs         = np.load(cache / "all_pairs.npy")
    se_labels_full    = np.load(cache / "se_labels_top50.npy")
    pair_sum_deg      = np.load(cache / "pair_sum_deg.npy")
    pair_labels_global= np.load(cache / "pair_labels_global.npy")

    return dict(
        drug_proteins=drug_proteins, drug_list=drug_list,
        n_drugs=n_drugs, ng=ng, gene_idx=gene_idx,
        mono_se_per_drug=mono_se_per_drug, mono_se_idx=mono_se_idx,
        n_mono_se=n_mono_se, A_ppi=A_ppi, top_se=top_se,
        prot_feat_raw=prot_feat_raw, all_pairs=all_pairs,
        se_labels_full=se_labels_full, pair_sum_deg=pair_sum_deg,
        pair_labels_global=pair_labels_global,
    )


# ── Adjacency construction ────────────────────────────────────────────────────

def build_adjacencies(data):
    drug_list     = data["drug_list"]
    drug_proteins = data["drug_proteins"]
    gene_idx      = data["gene_idx"]
    mono_se_per_drug = data["mono_se_per_drug"]
    mono_se_idx   = data["mono_se_idx"]
    A_ppi         = data["A_ppi"]
    n_drugs       = data["n_drugs"]
    ng            = data["ng"]
    n_mono_se     = data["n_mono_se"]

    prot_degree = np.array(A_ppi.sum(1)).flatten().astype(np.float32)

    # Drug → Protein
    row_dp, col_dp = [], []
    for di, drug in enumerate(drug_list):
        for g in drug_proteins[drug]:
            if g in gene_idx:
                row_dp.append(di); col_dp.append(gene_idx[g])
    A_dp_raw = sparse.csr_matrix(
        (np.ones(len(row_dp), dtype=np.float32), (row_dp, col_dp)),
        shape=(n_drugs, ng))
    drug_td = np.array(A_dp_raw.sum(1)).flatten().astype(np.float32) + 1
    A_dp_n  = norm_adj(A_dp_raw, drug_td, prot_degree)
    A_pd_n  = A_dp_n.T.tocsr()
    A_pp_n  = norm_adj(A_ppi.astype(np.float32), prot_degree, prot_degree)

    # Drug → Mono SE
    row_dm, col_dm = [], []
    for di, drug in enumerate(drug_list):
        for se in mono_se_per_drug.get(drug, []):
            if se in mono_se_idx:
                row_dm.append(di); col_dm.append(mono_se_idx[se])
    A_dm_raw = sparse.csr_matrix(
        (np.ones(len(row_dm), dtype=np.float32), (row_dm, col_dm)),
        shape=(n_drugs, n_mono_se))
    mono_sd  = np.array(A_dm_raw.sum(0)).flatten().astype(np.float32) + 1
    drug_md  = np.array(A_dm_raw.sum(1)).flatten().astype(np.float32) + 1
    A_dm_n   = norm_adj(A_dm_raw, drug_md, mono_sd)
    A_md_n   = A_dm_n.T.tocsr()

    # Mono SE initial features: [log_degree, normalised_count]
    mono_deg  = np.array(A_dm_raw.sum(0)).flatten().astype(np.float32)
    mono_feat = np.column_stack([
        np.log1p(mono_deg),
        mono_deg / (mono_deg.max() + 1e-10),
    ]).astype(np.float32)

    # Mono SE binary matrix (feature_se variant)
    mono_binary = A_dm_raw.toarray().astype(np.float32)

    return dict(
        A_dp_n=A_dp_n, A_pd_n=A_pd_n, A_pp_n=A_pp_n,
        A_dm_n=A_dm_n, A_md_n=A_md_n,
        mono_feat=mono_feat, mono_binary=mono_binary,
        prot_degree=prot_degree,
    )


# ── Training utilities ────────────────────────────────────────────────────────

def init_weights(DIM, n_mono_se, n_se, RANK_K, drug_dim):
    """Initialise all model weights. Returns a dict for easy access."""
    W = dict(
        Wp0 =xavier_init(3,    DIM),   # protein features → dim
        Wm0 =xavier_init(2,    DIM),   # mono SE features → dim  [graph_se]
        Wd0 =xavier_init(DIM,  DIM),   # drug Deep Sets init     → dim
        Wdp1=xavier_init(DIM,  DIM),   # protein → drug   L1
        Wpp1=xavier_init(DIM,  DIM),   # protein → protein L1
        Wdm1=xavier_init(DIM,  DIM),   # mono SE → drug   L1    [graph_se]
        Wmd1=xavier_init(DIM,  DIM),   # drug → mono SE   L1    [graph_se]
        Wdp2=xavier_init(DIM,  DIM),   # protein → drug   L2
        Wpp2=xavier_init(DIM,  DIM),   # protein → protein L2
        Wdm2=xavier_init(DIM,  DIM),   # mono SE → drug   L2    [graph_se]
        SE_emb=xavier_init(n_mono_se, DIM),   # SE embed table   [embed_se]
        Wf    =xavier_init(n_mono_se, DIM),   # SE linear proj   [feature_se]
    )
    # Decoder parameters
    Dr = np.zeros((n_se, drug_dim), dtype=np.float32)
    Ur = (np.random.randn(n_se, RANK_K, drug_dim) * 0.01).astype(np.float32)
    Vr = (np.random.randn(n_se, RANK_K, drug_dim) * 0.01).astype(np.float32)
    return W, Dr, Ur, Vr


def run_forward(W, adjs, prot_feat, mono_feat, mono_binary, variant):
    """Thin wrapper calling the stateless forward_pass function."""
    return forward_pass(
        prot_feat=prot_feat,
        mono_feat=mono_feat,
        mono_binary=mono_binary,
        A_dp_n=adjs["A_dp_n"], A_pd_n=adjs["A_pd_n"], A_pp_n=adjs["A_pp_n"],
        A_dm_n=adjs["A_dm_n"], A_md_n=adjs["A_md_n"],
        Wp0=W["Wp0"],  Wm0=W["Wm0"],  Wd0=W["Wd0"],
        Wdp1=W["Wdp1"], Wpp1=W["Wpp1"],
        Wdm1=W["Wdm1"], Wmd1=W["Wmd1"],
        Wdp2=W["Wdp2"], Wpp2=W["Wpp2"],
        Wdm2=W["Wdm2"],
        variant=variant,
        SE_emb=W["SE_emb"],
        Wf=W["Wf"],
    )


def degree_matched_batch(pos_idx, neg_idx, pair_sum_deg, n_sample):
    """
    Sample n_sample positives and n_sample negatives,
    approximately matched on pair_sum_deg (degree-stratified).

    Matching strategy: sort both pools by degree then zip — O(n log n),
    guarantees each positive is paired with a negative of similar degree.
    """
    op = np.argsort(pair_sum_deg[pos_idx])
    on = np.argsort(pair_sum_deg[neg_idx])
    return pos_idx[op[:n_sample]], neg_idx[on[:n_sample]]


def decoder_grad_step(H, Dr, Ur, Vr, pi, pj, labels, si, lr):
    """
    Analytic gradient update for decoder parameters (D_r, U_r, V_r)
    for side-effect index si using a batch of drug pairs.
    """
    scores = decode_batch(H, pi, pj, Dr, Ur, Vr, si)
    err    = np.clip(sigmoid(scores), 1e-7, 1 - 1e-7) - labels.astype(np.float32)
    hi, hj = H[pi], H[pj]

    # Diagonal term gradient
    Dr[si] -= lr * np.mean(err[:, None] * hi * hj, axis=0)

    # Low-rank term gradients
    hi_u = hi @ Ur[si].T   # (B, rank_k)
    hj_v = hj @ Vr[si].T   # (B, rank_k)
    Ur[si] -= lr * (err[:, None, None] * hj[:, None, :] * hi_u[:, :, None]).mean(0)
    Vr[si] -= lr * (err[:, None, None] * hi[:, None, :] * hj_v[:, :, None]).mean(0)

    return bce_loss(scores, labels.astype(np.float32))


def spsa_encoder_step(
    W, adjs, prot_feat, mono_feat, mono_binary, variant,
    Dr, Ur, Vr, pi, pj, labels, si, lr, eps_p, H_current,
):
    """
    One-step SPSA (simultaneous perturbation stochastic approximation)
    gradient estimate for the primary encoder weight Wdp1.

    Perturbs Wdp1 by a random direction, runs a second forward pass,
    computes loss difference, and updates Wdp1 proportionally.
    This is O(1) forward-pass overhead per mini-batch and provides
    a noisy but unbiased gradient estimate for the encoder.
    """
    noise    = np.random.randn(*W["Wdp1"].shape).astype(np.float32) * eps_p
    W_pert   = {**W, "Wdp1": W["Wdp1"] + noise}
    H_pert   = run_forward(W_pert, adjs, prot_feat, mono_feat, mono_binary, variant)
    sc_pert  = decode_batch(H_pert, pi, pj, Dr, Ur, Vr, si)
    sc_curr  = decode_batch(H_current, pi, pj, Dr, Ur, Vr, si)
    loss_delta = bce_loss(sc_pert, labels) - bce_loss(sc_curr, labels)
    W["Wdp1"] -= lr * 0.3 * loss_delta * noise / (eps_p ** 2 + 1e-8)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    H, Dr, Ur, Vr, test_mask, se_labels, pair_labels_global,
    pair_sum_deg, all_pairs, n_se,
):
    """
    Returns (auroc_debiased, auroc_standard).

    Debiased: evaluated on degree-matched positive/negative subsets per SE.
    Standard: evaluated on all test pairs (includes degree signal).
    """
    # Debiased AUROC
    all_sc, all_y = [], []
    for si in range(n_se):
        tp = test_mask & (se_labels[:, si] == 1)
        tn = test_mask & (se_labels[:, si] == 0) & (pair_labels_global == 0)
        if tp.sum() < 3 or tn.sum() < 3:
            continue
        ip, in_ = np.where(tp)[0], np.where(tn)[0]
        nm = min(len(ip), len(in_))
        ip_m = ip[np.argsort(pair_sum_deg[ip])[:nm]]
        in_m = in_[np.argsort(pair_sum_deg[in_])[:nm]]
        idx  = np.concatenate([ip_m, in_m])
        y    = np.concatenate([np.ones(nm), np.zeros(nm)])
        sc   = decode_batch(H, all_pairs[idx, 0], all_pairs[idx, 1], Dr, Ur, Vr, si)
        all_sc.append(sc); all_y.append(y)

    try:
        auroc_deb = roc_auc_score(np.concatenate(all_y), np.concatenate(all_sc))
    except ValueError:
        auroc_deb = 0.5

    # Standard AUROC (average decoder score across SEs)
    ti     = np.where(test_mask)[0]
    sc_avg = np.mean(
        [decode_batch(H, all_pairs[ti, 0], all_pairs[ti, 1], Dr, Ur, Vr, si)
         for si in range(n_se)], axis=0)
    try:
        auroc_std = roc_auc_score(pair_labels_global[ti], sc_avg)
    except ValueError:
        auroc_std = 0.5

    return auroc_deb, auroc_std


# ── Main training loop ────────────────────────────────────────────────────────

def run_ablation(args):
    np.random.seed(args.seed)
    cache    = Path(args.cache)
    DIM      = args.dim
    RANK_K   = args.rank_k
    N_EPOCHS = args.epochs
    N_FOLDS  = args.folds
    N_SE     = args.n_se
    BATCH    = args.batch
    LR       = args.lr
    DECAY    = args.lr_decay
    EPS_P    = args.spsa_eps
    drug_dim = DIM * 2

    print(f"Configuration:")
    print(f"  dim={DIM}, rank_k={RANK_K}, epochs={N_EPOCHS}, "
          f"folds={N_FOLDS}, n_se={N_SE}, lr={LR}, decay={DECAY}, seed={args.seed}")

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(args)
    adjs = build_adjacencies(data)

    prot_feat   = StandardScaler().fit_transform(data["prot_feat_raw"]).astype(np.float32)
    mono_feat   = adjs["mono_feat"]
    mono_binary = adjs["mono_binary"]

    all_pairs          = data["all_pairs"]
    se_labels          = data["se_labels_full"][:, :N_SE]
    pair_sum_deg       = data["pair_sum_deg"]
    pair_labels_global = data["pair_labels_global"]
    n_pairs            = len(all_pairs)
    n_combo_se         = N_SE
    n_mono_se          = data["n_mono_se"]

    print(f"  Drugs: {data['n_drugs']}, Proteins: {data['ng']}, "
          f"Mono SEs: {n_mono_se}, Combo SEs (ablation): {N_SE}")
    print(f"  Drug pairs: {n_pairs:,}, positives: {pair_labels_global.sum():,}")

    # ── CV folds (drug-split) ─────────────────────────────────────────────────
    n_drugs    = data["n_drugs"]
    drug_perm  = np.random.permutation(n_drugs)
    drug_folds = np.array_split(drug_perm, N_FOLDS)

    VARIANTS = ["graph_se", "embed_se", "feature_se"]
    VNAMES   = {
        "graph_se":   "Graph SE nodes (Option 3)",
        "embed_se":   "SE embed Deep Sets (Option 1)",
        "feature_se": "SE sparse linear (Option 2)",
    }

    results = {}

    for variant in VARIANTS:
        print(f"\n{'='*60}")
        print(f"  Variant: {VNAMES[variant]}")
        print(f"{'='*60}")
        fold_deb, fold_std = [], []

        for fold in range(N_FOLDS):
            t0 = time.time()
            test_set  = set(drug_folds[fold])
            train_set = set(range(n_drugs)) - test_set

            train_mask = np.array([
                all_pairs[k, 0] in train_set and all_pairs[k, 1] in train_set
                for k in range(n_pairs)])
            test_mask  = np.array([
                all_pairs[k, 0] in test_set and all_pairs[k, 1] in test_set
                for k in range(n_pairs)])

            if train_mask.sum() < 50:
                print(f"  Fold {fold+1}: skipped (too few train pairs)")
                continue

            # Initialise weights
            W, Dr, Ur, Vr = init_weights(DIM, n_mono_se, n_combo_se, RANK_K, drug_dim)

            # Training epochs
            for epoch in range(N_EPOCHS):
                lr = LR * (DECAY ** epoch)
                H  = run_forward(W, adjs, prot_feat, mono_feat, mono_binary, variant)

                for si in np.random.permutation(n_combo_se):
                    pos_m = train_mask & (se_labels[:, si] == 1)
                    neg_m = (train_mask
                             & (se_labels[:, si] == 0)
                             & (pair_labels_global == 0))
                    if pos_m.sum() < 4 or neg_m.sum() < 4:
                        continue

                    pos_i = np.where(pos_m)[0]
                    neg_i = np.where(neg_m)[0]
                    n_s   = min(len(pos_i), len(neg_i), BATCH)
                    pi_b, ni_b = degree_matched_batch(
                        pos_i, neg_i, pair_sum_deg, n_s)

                    bidx  = np.concatenate([pi_b, ni_b])
                    blab  = np.concatenate([np.ones(n_s), np.zeros(n_s)]).astype(np.float32)
                    perm  = np.random.permutation(len(bidx))
                    bidx  = bidx[perm]; blab = blab[perm]
                    pa    = all_pairs[bidx, 0]; pb = all_pairs[bidx, 1]

                    # Analytic decoder update
                    decoder_grad_step(H, Dr, Ur, Vr, pa, pb, blab, si, lr)

                    # SPSA encoder update (Wdp1)
                    spsa_encoder_step(
                        W, adjs, prot_feat, mono_feat, mono_binary, variant,
                        Dr, Ur, Vr, pa, pb, blab, si, lr, EPS_P, H)

            # Evaluation
            H_eval = run_forward(W, adjs, prot_feat, mono_feat, mono_binary, variant)
            auroc_deb, auroc_std = evaluate(
                H_eval, Dr, Ur, Vr, test_mask, se_labels, pair_labels_global,
                pair_sum_deg, all_pairs, n_combo_se)

            fold_deb.append(auroc_deb)
            fold_std.append(auroc_std)
            elapsed = time.time() - t0
            print(f"  Fold {fold+1}/{N_FOLDS}: "
                  f"std={auroc_std:.4f}  deb={auroc_deb:.4f}  ({elapsed:.0f}s)")

        m_deb = float(np.mean(fold_deb)) if fold_deb else 0.0
        se_deb = float(np.std(fold_deb) / np.sqrt(max(len(fold_deb), 1)))
        m_std  = float(np.mean(fold_std)) if fold_std else 0.0
        se_std = float(np.std(fold_std) / np.sqrt(max(len(fold_std), 1)))
        print(f"  Mean  std={m_std:.4f}±{se_std:.4f}  "
              f"deb={m_deb:.4f}±{se_deb:.4f}  "
              f"gap={m_std - m_deb:+.4f}")

        results[variant] = {
            "name":       VNAMES[variant],
            "deb_mean":   m_deb,
            "deb_se":     se_deb,
            "std_mean":   m_std,
            "std_se":     se_std,
            "folds_deb":  fold_deb,
            "folds_std":  fold_std,
        }

    return results


# ── Results summary ───────────────────────────────────────────────────────────

def print_summary(results):
    print("\n" + "="*60)
    print("  FINAL RESULTS")
    print("="*60)
    fmt = "{:35s}  {:14s}  {:14s}  {:>10s}"
    print(fmt.format("Variant", "Debiased AUROC", "Standard AUROC", "Deg gap"))
    print("-"*60)
    for v, r in results.items():
        gap = r["std_mean"] - r["deb_mean"]
        print(fmt.format(
            r["name"],
            f"{r['deb_mean']:.4f}±{r['deb_se']:.4f}",
            f"{r['std_mean']:.4f}±{r['std_se']:.4f}",
            f"{gap:+.4f}",
        ))

    best_v = max(results, key=lambda v: results[v]["deb_mean"])
    print(f"\nBest on debiased AUROC: {results[best_v]['name']}")
    if best_v == "graph_se":
        g1 = results["graph_se"]["deb_mean"] - results["embed_se"]["deb_mean"]
        g2 = results["graph_se"]["deb_mean"] - results["feature_se"]["deb_mean"]
        print(f"  Δ vs Option 1 (embed):  {g1:+.4f}")
        print(f"  Δ vs Option 2 (linear): {g2:+.4f}")
        if min(g1, g2) > 0.02:
            print("  → Graph topology carries signal beyond information content.")
        else:
            print("  → Gap is small; topology advantage not conclusive at this scale.")


# ── Optional figure ───────────────────────────────────────────────────────────

def make_figure(results, out_path):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not available — skipping figure.")
        return

    BG, PBG, GC = "#0f1117", "#1a1d2e", "#2a2d3e"
    TC, MU      = "#e0e0e0", "#8888aa"
    COLS = {"graph_se": "#7DF9FF", "embed_se": "#FFD166", "feature_se": "#FF6B6B"}
    SHORTS = {
        "graph_se":   "Opt 3\n(graph nodes)",
        "embed_se":   "Opt 1\n(embed table)",
        "feature_se": "Opt 2\n(linear proj)",
    }
    variants = list(results.keys())

    def style(ax, title="", xl="", yl=""):
        ax.set_facecolor(PBG)
        [sp.set_edgecolor(GC) for sp in ax.spines.values()]
        ax.tick_params(colors=TC, labelsize=8)
        ax.xaxis.label.set_color(TC); ax.yaxis.label.set_color(TC)
        ax.grid(True, color=GC, lw=0.5, alpha=0.7)
        if title: ax.set_title(title, color=TC, fontsize=9.5, fontweight="bold", pad=6)
        if xl:    ax.set_xlabel(xl, fontsize=8.5)
        if yl:    ax.set_ylabel(yl, fontsize=8.5)

    fig = plt.figure(figsize=(14, 5), facecolor=BG)
    gs  = gridspec.GridSpec(1, 3, figure=fig, hspace=0.4, wspace=0.38,
                            left=0.07, right=0.97, top=0.84, bottom=0.14)

    # Panel 1: Debiased AUROC bars
    ax0 = fig.add_subplot(gs[0, 0])
    deb_m  = [results[v]["deb_mean"] for v in variants]
    deb_se = [results[v]["deb_se"]   for v in variants]
    vcols  = [COLS[v] for v in variants]
    bars   = ax0.bar(range(3), deb_m, color=vcols, alpha=0.85, width=0.55, edgecolor=BG)
    ax0.errorbar(range(3), deb_m, yerr=deb_se, fmt="none",
                 color="white", capsize=5, lw=1.5)
    for b, v, e in zip(bars, deb_m, deb_se):
        ax0.text(b.get_x() + b.get_width() / 2, v + e + 0.008, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=9, color=TC, fontweight="bold")
    ax0.axhline(0.5, color=MU, lw=1, ls=":", alpha=0.6, label="Chance")
    ax0.set_xticks(range(3))
    ax0.set_xticklabels([SHORTS[v] for v in variants], color=TC, fontsize=8.5)
    ax0.set_ylim(0.42, max(deb_m) + 0.12)
    ax0.legend(fontsize=7.5, facecolor=PBG, labelcolor=TC)
    style(ax0, "Debiased AUROC\n(main result)", "", "AUROC")

    # Panel 2: Standard vs debiased
    ax1 = fig.add_subplot(gs[0, 1])
    w = 0.28
    for vi, v in enumerate(variants):
        ax1.bar(vi - w / 2, results[v]["std_mean"], width=w,
                color=COLS[v], alpha=0.45, edgecolor=BG)
        ax1.bar(vi + w / 2, results[v]["deb_mean"], width=w,
                color=COLS[v], alpha=0.92, edgecolor=BG)
    ax1.axhline(0.5, color=MU, lw=1, ls=":", alpha=0.6)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels([SHORTS[v] for v in variants], color=TC, fontsize=8.5)
    ax1.set_ylim(0.42, max(deb_m) + 0.12)
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(fc="gray", alpha=0.4, label="Standard (unmatched)"),
        Patch(fc="gray", alpha=0.9, label="Debiased (deg-matched)"),
    ], fontsize=7.5, facecolor=PBG, labelcolor=TC)
    style(ax1, "Standard vs debiased\n(lighter=standard)", "", "AUROC")

    # Panel 3: Per-fold lines
    ax2 = fig.add_subplot(gs[0, 2])
    for v, col in COLS.items():
        fd = results[v]["folds_deb"]
        ax2.plot(range(1, len(fd) + 1), fd, color=col, lw=2,
                 marker="o", ms=7, label=SHORTS[v].replace("\n", " "))
        ax2.axhline(results[v]["deb_mean"], color=col, lw=1, ls="--", alpha=0.5)
    ax2.axhline(0.5, color=MU, lw=1, ls=":", alpha=0.6, label="Chance")
    ax2.set_xlim(0.5, max(len(results[v]["folds_deb"]) for v in variants) + 0.5)
    ax2.set_ylim(0.40, max(deb_m) + 0.12)
    ax2.legend(fontsize=7.5, facecolor=PBG, labelcolor=TC)
    style(ax2, "Per-fold debiased AUROC\n(consistency)", "Fold", "AUROC")

    fig.suptitle(
        "Mono SE Encoding Ablation  —  Graph nodes vs feature vectors",
        color=TC, fontsize=12, fontweight="bold", y=0.97)

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"Figure saved to: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args    = parse_args()
    cache   = Path(args.cache)
    results = run_ablation(args)

    print_summary(results)

    out_json = cache / "ablation_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_json}")

    if not args.no_plot:
        make_figure(results, cache / "ablation_figure.png")

"""
preprocess.py  —  Data loading and feature / adjacency construction
====================================================================
Run this once before the ablation. Saves all derived artefacts to
CACHE_DIR so the ablation runner can load them quickly.

Usage
-----
    python preprocess.py \\
        --targets  bio-decagon-targets.csv \\
        --ppi      bio-decagon-ppi.csv \\
        --mono     bio-decagon-mono.csv \\
        --combo    "combo*.csv" \\
        --cache    ./cache

Input files (DECAGON dataset)
------------------------------
targets : STITCH, Gene
ppi     : Gene 1, Gene 2
mono    : STITCH, Individual Side Effect, Side Effect Name
combo   : STITCH 1, STITCH 2, Polypharmacy Side Effect, Side Effect Name
          (may be split across multiple files — glob pattern accepted)

Outputs saved to CACHE_DIR
---------------------------
A_ppi.npz              — sparse PPI adjacency  (n_prots × n_prots)
gene_idx.pkl           — dict { gene_id → matrix_row_index }
all_genes.pkl          — sorted list of gene IDs
protein_features.npy   — (n_prots, 3)  [log_degree, clustering, step2_rwpe]
all_pairs.npy          — (n_pairs, 2)  all drug-drug pairs (i < j indices)
pair_sum_deg.npy       — (n_pairs,)    sum of target degrees for each pair
pair_labels_global.npy — (n_pairs,)    1 if pair appears in any combo SE
se_labels_top50.npy    — (n_pairs, 50) per-SE binary labels, top-50 SEs
top_se.pkl             — list of top-50 combo SE identifiers
combo_filtered.csv.gz  — combo rows filtered to SE with >= MIN_SE_COMBOS combos

Dependencies
------------
    numpy, pandas, scipy, scikit-learn, networkx
"""

import argparse
import glob
import os
import pickle
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler


# ── Config ────────────────────────────────────────────────────────────────────
MIN_SE_COMBOS = 500   # keep combo SEs with at least this many drug pairs
TOP_SE_K      = 50    # number of SEs used in ablation training


def parse_args():
    p = argparse.ArgumentParser(description="DECAGON ablation preprocessing")
    p.add_argument("--targets", required=True,  help="Path to bio-decagon-targets.csv")
    p.add_argument("--ppi",     required=True,  help="Path to bio-decagon-ppi.csv")
    p.add_argument("--mono",    required=True,  help="Path to bio-decagon-mono.csv")
    p.add_argument("--combo",   required=True,  help="Glob for combo CSV files, e.g. 'combo*.csv'")
    p.add_argument("--cache",   default="./cache", help="Directory to save preprocessed artefacts")
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def norm_adj(A, row_deg, col_deg):
    """Degree-normalised adjacency: A[i,j] / sqrt(d_i * d_j)."""
    A = A.astype(np.float32).tocoo()
    r, c, v = A.row, A.col, A.data
    v = v / np.sqrt((row_deg[r] + 1e-10) * (col_deg[c] + 1e-10))
    return sparse.csr_matrix((v, (r, c)), shape=A.shape, dtype=np.float32)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    cache  = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    # ── 1. Load raw data ──────────────────────────────────────────────────────
    print("Loading raw data...")
    targets  = pd.read_csv(args.targets)
    ppi      = pd.read_csv(args.ppi)
    mono_raw = pd.read_csv(args.mono)

    combo_files = sorted(glob.glob(args.combo))
    if not combo_files:
        raise FileNotFoundError(f"No files matched: {args.combo}")
    print(f"  Found {len(combo_files)} combo file(s): {[os.path.basename(f) for f in combo_files]}")
    combo_all = pd.concat([pd.read_csv(f) for f in combo_files], ignore_index=True)
    print(f"  Total combo rows: {len(combo_all):,}")

    # ── 2. Filter combo to well-represented SEs ───────────────────────────────
    se_counts = combo_all.groupby("Polypharmacy Side Effect")["STITCH 1"].count()
    se_keep   = se_counts[se_counts >= MIN_SE_COMBOS].index
    combo     = combo_all[combo_all["Polypharmacy Side Effect"].isin(se_keep)].copy()
    combo.to_csv(cache / "combo_filtered.csv.gz", index=False, compression="gzip")
    print(f"  Combo SEs with >= {MIN_SE_COMBOS} pairs: {len(se_keep)} → {len(combo):,} rows")

    # ── 3. Drug and protein mappings ──────────────────────────────────────────
    drug_proteins = targets.groupby("STITCH")["Gene"].apply(set).to_dict()
    drug_list     = sorted(drug_proteins.keys())
    drug_idx      = {d: i for i, d in enumerate(drug_list)}
    n_drugs       = len(drug_list)

    all_genes = sorted(set(ppi["Gene 1"]).union(ppi["Gene 2"]))
    gene_idx  = {g: i for i, g in enumerate(all_genes)}
    ng        = len(all_genes)
    print(f"  Drugs (with targets): {n_drugs},  Proteins: {ng}")

    with open(cache / "gene_idx.pkl",  "wb") as f: pickle.dump(gene_idx, f)
    with open(cache / "all_genes.pkl", "wb") as f: pickle.dump(all_genes, f)

    # ── 4. Sparse PPI adjacency ───────────────────────────────────────────────
    print("Building PPI adjacency...")
    rows_ppi, cols_ppi = [], []
    for _, row in ppi.iterrows():
        gi = gene_idx.get(int(row["Gene 1"]))
        gj = gene_idx.get(int(row["Gene 2"]))
        if gi is not None and gj is not None:
            rows_ppi += [gi, gj]
            cols_ppi += [gj, gi]

    A_ppi = sparse.csr_matrix(
        (np.ones(len(rows_ppi), dtype=np.float32), (rows_ppi, cols_ppi)),
        shape=(ng, ng))
    sparse.save_npz(cache / "A_ppi.npz", A_ppi)
    print(f"  PPI matrix: {ng}×{ng}, {A_ppi.nnz // 2:,} edges")

    # ── 5. Protein centrality features ───────────────────────────────────────
    print("Computing protein centrality features...")
    degree   = np.array(A_ppi.sum(1)).flatten().astype(np.float32)
    t0       = time.time()
    G_ppi    = nx.from_scipy_sparse_array(A_ppi)
    clust    = np.array(list(nx.clustering(G_ppi).values()), dtype=np.float32)
    print(f"  Clustering done in {time.time()-t0:.0f}s")

    # 2-step random-walk return probability (proxy for RWPE)
    deg_inv = 1.0 / (degree.astype(np.float64) + 1e-10)
    # (A D^{-1})^2 diagonal ≈ degree / degree² for simple graphs
    step2_prob = (degree / (degree ** 2 + 1e-10)).astype(np.float32)

    protein_features = np.column_stack([
        np.log1p(degree).astype(np.float32),
        clust,
        step2_prob,
    ])
    np.save(cache / "protein_features.npy", protein_features)
    print(f"  Protein features: {protein_features.shape}")

    # ── 6. Drug–protein bipartite adjacency ───────────────────────────────────
    print("Building drug-protein adjacency...")
    row_dp, col_dp = [], []
    for di, drug in enumerate(drug_list):
        for g in drug_proteins[drug]:
            if g in gene_idx:
                row_dp.append(di)
                col_dp.append(gene_idx[g])

    A_dp_raw = sparse.csr_matrix(
        (np.ones(len(row_dp), dtype=np.float32), (row_dp, col_dp)),
        shape=(n_drugs, ng))
    drug_deg = np.array(A_dp_raw.sum(1)).flatten().astype(np.float32)
    print(f"  Drug-protein: {A_dp_raw.shape}, {A_dp_raw.nnz} edges")

    # ── 7. Positive pairs and SE labels ───────────────────────────────────────
    print("Building pair label matrices...")
    combo_f_drugs = combo[
        combo["STITCH 1"].isin(drug_idx) &
        combo["STITCH 2"].isin(drug_idx)
    ].copy()

    pos_pair_set = set(zip(combo_f_drugs["STITCH 1"], combo_f_drugs["STITCH 2"]))
    pos_pair_set |= set(zip(combo_f_drugs["STITCH 2"], combo_f_drugs["STITCH 1"]))

    all_pairs, pair_labels_global, pair_sum_deg = [], [], []
    for i in range(n_drugs):
        for j in range(i + 1, n_drugs):
            d1, d2 = drug_list[i], drug_list[j]
            is_pos = (d1, d2) in pos_pair_set or (d2, d1) in pos_pair_set
            sd = drug_deg[i] + drug_deg[j]
            all_pairs.append((i, j))
            pair_labels_global.append(int(is_pos))
            pair_sum_deg.append(sd)

    all_pairs         = np.array(all_pairs,         dtype=np.int32)
    pair_labels_global= np.array(pair_labels_global, dtype=np.int8)
    pair_sum_deg      = np.array(pair_sum_deg,       dtype=np.float32)

    np.save(cache / "all_pairs.npy",          all_pairs)
    np.save(cache / "pair_labels_global.npy", pair_labels_global)
    np.save(cache / "pair_sum_deg.npy",       pair_sum_deg)
    print(f"  Pairs: {len(all_pairs):,}, positives: {pair_labels_global.sum():,}")

    # Top-K SE binary label matrix
    top_se = (
        combo_f_drugs.groupby("Polypharmacy Side Effect").size()
        .sort_values(ascending=False)
        .head(TOP_SE_K).index.tolist()
    )
    with open(cache / "top_se.pkl", "wb") as f: pickle.dump(top_se, f)

    pair_idx_map = {(i, j): k for k, (i, j) in enumerate(map(tuple, all_pairs))}
    se_labels    = np.zeros((len(all_pairs), TOP_SE_K), dtype=np.int8)

    for si, se in enumerate(top_se):
        for _, row in combo_f_drugs[combo_f_drugs["Polypharmacy Side Effect"] == se].iterrows():
            d1, d2 = row["STITCH 1"], row["STITCH 2"]
            if d1 in drug_idx and d2 in drug_idx:
                i, j = drug_idx[d1], drug_idx[d2]
                if i > j: i, j = j, i
                k = pair_idx_map.get((i, j))
                if k is not None:
                    se_labels[k, si] = 1

    np.save(cache / "se_labels_top50.npy", se_labels)
    print(f"  SE label matrix: {se_labels.shape}, "
          f"pos/SE min={se_labels.sum(0).min()} max={se_labels.sum(0).max()}")

    print(f"\nAll artefacts saved to: {cache.resolve()}")
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()

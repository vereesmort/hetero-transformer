"""
Data loading and heterogeneous graph construction for Bio-DECAGON HGT.

Constructs:
  - Drug node features: bag-of-mono-side-effects (binary vector)
  - Protein node features: log-degree in PPI graph (simple but effective baseline)
  - Edge index drug->protein  (targets)
  - Edge index protein->protein (PPI)
  - Drug pair dataset for combo side effects (train/val/test split)

combo_path is kept separate since the file is ~200MB and not uploaded.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GraphData:
    # Node features
    drug_feat: Tensor           # (N_d, mono_se_dim)
    prot_feat: Tensor           # (N_p, prot_feat_dim)

    # Edges
    edge_index_dp: Tensor       # (2, E_dp)  drug->protein
    edge_index_pp: Tensor       # (2, E_pp)  protein->protein

    # Index mappings
    drug_to_idx: Dict[str, int]
    prot_to_idx: Dict[str, int]
    se_combo_to_idx: Dict[str, int]
    se_mono_to_idx: Dict[str, int]

    # Stats
    num_drugs: int
    num_proteins: int
    num_combo_se: int
    num_mono_se: int


@dataclass
class SplitData:
    """Train/val/test edge splits for combo side effect prediction."""
    # Each tensor row: [drug_u_idx, drug_v_idx, se_idx, label]
    train_pos: Tensor   # positive (known) drug pairs
    train_neg: Tensor   # negative samples
    val_pos: Tensor
    val_neg: Tensor
    test_pos: Tensor
    test_neg: Tensor


# ──────────────────────────────────────────────────────────────────────────────
# Graph construction
# ──────────────────────────────────────────────────────────────────────────────

def load_graph(
    mono_path: str,
    ppi_path: str,
    targets_path: str,
    combo_path: Optional[str] = None,
    min_combo_se_freq: int = 500,
    verbose: bool = True,
) -> Tuple[GraphData, Optional[pd.DataFrame]]:
    """
    Load all CSV files and build the heterogeneous graph.

    Args:
        combo_path: path to bio-decagon-combo.csv (optional for feature building)
        min_combo_se_freq: only keep combo SEs with >= this many drug pairs
    """

    def vprint(*args):
        if verbose:
            print(*args)

    # ── Load raw files ─────────────────────────────────────────────────────
    vprint("Loading mono side effects...")
    mono = pd.read_csv(mono_path)
    mono.columns = ['drug', 'se_id', 'se_name']

    vprint("Loading PPI...")
    ppi = pd.read_csv(ppi_path)
    ppi.columns = ['gene1', 'gene2']
    # Ensure undirected
    ppi_rev = ppi.rename(columns={'gene1': 'gene2', 'gene2': 'gene1'})
    ppi = pd.concat([ppi, ppi_rev], ignore_index=True).drop_duplicates()

    vprint("Loading drug-protein targets...")
    targets = pd.read_csv(targets_path)
    targets.columns = ['drug', 'gene']

    combo_df = None
    if combo_path and os.path.exists(combo_path):
        vprint("Loading combo side effects (large file)...")
        combo_df = pd.read_csv(combo_path)
        combo_df.columns = ['drug1', 'drug2', 'se_id', 'se_name']

    # ── Build node indices ─────────────────────────────────────────────────
    all_drugs = sorted(set(mono['drug']) | set(targets['drug']))
    if combo_df is not None:
        all_drugs = sorted(set(all_drugs) | set(combo_df['drug1']) | set(combo_df['drug2']))

    all_proteins = sorted(set(ppi['gene1']) | set(ppi['gene2']) | set(targets['gene'].astype(str)))
    # targets uses string STITCH IDs, PPI uses int gene IDs
    targets['gene'] = targets['gene'].astype(str)
    ppi['gene1'] = ppi['gene1'].astype(str)
    ppi['gene2'] = ppi['gene2'].astype(str)

    all_proteins = sorted(set(ppi['gene1']) | set(ppi['gene2']) | set(targets['gene']))

    drug_to_idx = {d: i for i, d in enumerate(all_drugs)}
    prot_to_idx = {p: i for i, p in enumerate(all_proteins)}

    N_d = len(drug_to_idx)
    N_p = len(prot_to_idx)
    vprint(f"  Drugs: {N_d}, Proteins: {N_p}")

    # ── Mono SE index ──────────────────────────────────────────────────────
    all_mono_se = sorted(mono['se_id'].unique())
    se_mono_to_idx = {s: i for i, s in enumerate(all_mono_se)}
    num_mono_se = len(se_mono_to_idx)
    vprint(f"  Mono SEs: {num_mono_se}")

    # ── Drug features: bag-of-mono-SE (binary) ─────────────────────────────
    drug_feat = np.zeros((N_d, num_mono_se), dtype=np.float32)
    for _, row in mono.iterrows():
        if row['drug'] in drug_to_idx and row['se_id'] in se_mono_to_idx:
            drug_feat[drug_to_idx[row['drug']], se_mono_to_idx[row['se_id']]] = 1.0

    # L2-normalize each drug's feature vector (important for high-dim BoW)
    norms = np.linalg.norm(drug_feat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    drug_feat = drug_feat / norms

    vprint(f"  Drug feat dim: {drug_feat.shape[1]}, non-zero drugs: {(drug_feat.sum(1) > 0).sum()}")

    # ── Protein features: log-degree + scaled degree ───────────────────────
    # Simple but biologically meaningful: highly connected proteins (hubs) are
    # more pharmacologically relevant
    degree = np.zeros(N_p, dtype=np.float32)
    for g in ppi['gene1']:
        if g in prot_to_idx:
            degree[prot_to_idx[g]] += 1

    # Also count drug-target connections
    drug_degree = np.zeros(N_p, dtype=np.float32)
    for g in targets['gene']:
        if g in prot_to_idx:
            drug_degree[prot_to_idx[g]] += 1

    prot_feat = np.stack([
        np.log1p(degree),
        np.log1p(drug_degree),
        (degree > 0).astype(np.float32),   # is in PPI
        (drug_degree > 0).astype(np.float32),  # is a drug target
    ], axis=1).astype(np.float32)  # (N_p, 4)

    # ── Edge index: drug -> protein ────────────────────────────────────────
    dp_src, dp_dst = [], []
    for _, row in targets.iterrows():
        if row['drug'] in drug_to_idx and row['gene'] in prot_to_idx:
            dp_src.append(drug_to_idx[row['drug']])
            dp_dst.append(prot_to_idx[row['gene']])

    edge_index_dp = torch.tensor([dp_src, dp_dst], dtype=torch.long)
    vprint(f"  Drug->Protein edges: {edge_index_dp.size(1)}")

    # ── Edge index: protein -> protein ─────────────────────────────────────
    pp_src, pp_dst = [], []
    for _, row in ppi.iterrows():
        if row['gene1'] in prot_to_idx and row['gene2'] in prot_to_idx:
            pp_src.append(prot_to_idx[row['gene1']])
            pp_dst.append(prot_to_idx[row['gene2']])

    edge_index_pp = torch.tensor([pp_src, pp_dst], dtype=torch.long)
    vprint(f"  Protein->Protein edges: {edge_index_pp.size(1)}")

    # ── Combo SE index (filter to >= 500 occurrences) ─────────────────────
    se_combo_to_idx = {}
    if combo_df is not None:
        se_counts = combo_df.groupby('se_id').size()
        valid_se = se_counts[se_counts >= min_combo_se_freq].index.tolist()
        valid_se = sorted(valid_se)
        se_combo_to_idx = {s: i for i, s in enumerate(valid_se)}
        combo_df = combo_df[combo_df['se_id'].isin(se_combo_to_idx)]
        combo_df = combo_df[
            combo_df['drug1'].isin(drug_to_idx) & combo_df['drug2'].isin(drug_to_idx)
        ].copy()
        vprint(f"  Combo SEs (>={min_combo_se_freq} pairs): {len(se_combo_to_idx)}")
        vprint(f"  Combo drug pairs after filter: {len(combo_df)}")

    graph = GraphData(
        drug_feat=torch.tensor(drug_feat),
        prot_feat=torch.tensor(prot_feat),
        edge_index_dp=edge_index_dp,
        edge_index_pp=edge_index_pp,
        drug_to_idx=drug_to_idx,
        prot_to_idx=prot_to_idx,
        se_combo_to_idx=se_combo_to_idx,
        se_mono_to_idx=se_mono_to_idx,
        num_drugs=N_d,
        num_proteins=N_p,
        num_combo_se=len(se_combo_to_idx),
        num_mono_se=num_mono_se,
    )

    return graph, combo_df


# ──────────────────────────────────────────────────────────────────────────────
# Train/val/test split + negative sampling
# ──────────────────────────────────────────────────────────────────────────────

def build_splits(
    graph: GraphData,
    combo_df: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    neg_ratio: float = 1.0,    # negatives per positive
    seed: int = 42,
    hard_neg_ratio: float = 0.5,  # fraction of negatives that are "hard" (share target)
) -> SplitData:
    """
    Build train/val/test splits with negative sampling.

    Positive edges: known drug-drug combo SE pairs.
    Negative edges: drug pairs NOT in combo_df for a given SE.
      - Random negatives: random drug pairs
      - Hard negatives: drug pairs that share >=1 protein target but no known SE
                        (biologically plausible, harder to discriminate)

    The split is stratified at the drug-pair level, not SE level,
    to prevent the model from memorising drug-pair structures.
    """
    rng = np.random.default_rng(seed)

    drug_to_idx = graph.drug_to_idx
    se_to_idx = graph.se_combo_to_idx
    N_d = graph.num_drugs

    # ── Index positives ────────────────────────────────────────────────────
    records = []
    for _, row in combo_df.iterrows():
        u = drug_to_idx.get(row['drug1'])
        v = drug_to_idx.get(row['drug2'])
        r = se_to_idx.get(row['se_id'])
        if u is not None and v is not None and r is not None:
            if u > v:  # canonical ordering
                u, v = v, u
            records.append((u, v, r))

    pos_array = np.array(records, dtype=np.int64)   # (M, 3)
    pos_set = set(map(tuple, pos_array))

    # ── Shuffle and split by unique (drug_u, drug_v) pairs ────────────────
    pair_ids = np.unique(pos_array[:, :2], axis=0)  # unique drug pairs
    rng.shuffle(pair_ids)

    n_val = int(len(pair_ids) * val_ratio)
    n_test = int(len(pair_ids) * test_ratio)

    val_pairs = set(map(tuple, pair_ids[:n_val].tolist()))
    test_pairs = set(map(tuple, pair_ids[n_val:n_val + n_test].tolist()))

    def is_val(u, v):   return (min(u,v), max(u,v)) in val_pairs
    def is_test(u, v):  return (min(u,v), max(u,v)) in test_pairs

    train_pos, val_pos, test_pos = [], [], []
    for u, v, r in pos_array:
        if is_test(u, v):   test_pos.append((u, v, r))
        elif is_val(u, v):  val_pos.append((u, v, r))
        else:               train_pos.append((u, v, r))

    # ── Build hard-negative candidate list ────────────────────────────────
    # Drugs sharing >=1 protein target
    dp_src = graph.edge_index_dp[0].numpy()
    dp_dst = graph.edge_index_dp[1].numpy()
    prot_to_drugs: Dict = {}
    for d, p in zip(dp_src, dp_dst):
        prot_to_drugs.setdefault(p, set()).add(int(d))

    hard_neg_candidates = set()
    for drugs in prot_to_drugs.values():
        drugs = list(drugs)
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                u, v = min(drugs[i], drugs[j]), max(drugs[i], drugs[j])
                hard_neg_candidates.add((u, v))

    hard_neg_list = list(hard_neg_candidates)
    vprint = lambda *a: None  # quiet inside function

    def sample_negatives(pos_list, n_neg_total, hard_frac=hard_neg_ratio):
        """Sample negatives for a given positive set."""
        pos_arr = np.array(pos_list, dtype=np.int64) if pos_list else np.empty((0,3), dtype=np.int64)
        num_se = graph.num_combo_se
        negs = []
        n_hard = int(n_neg_total * hard_frac)
        n_rand = n_neg_total - n_hard

        # Hard negatives
        attempts = 0
        hard_used = set()
        while len(negs) < n_hard and attempts < n_hard * 20:
            attempts += 1
            if not hard_neg_list:
                break
            idx = rng.integers(len(hard_neg_list))
            u, v = hard_neg_list[idx]
            r = int(rng.integers(num_se))
            if (u, v, r) not in pos_set and (u, v, r) not in hard_used:
                negs.append((u, v, r))
                hard_used.add((u, v, r))

        # Random negatives
        rand_used = set()
        attempts = 0
        while len(negs) < n_neg_total and attempts < n_rand * 20:
            attempts += 1
            u = int(rng.integers(N_d))
            v = int(rng.integers(N_d))
            if u == v:
                continue
            u, v = min(u, v), max(u, v)
            r = int(rng.integers(num_se))
            if (u, v, r) not in pos_set and (u, v, r) not in rand_used:
                negs.append((u, v, r))
                rand_used.add((u, v, r))

        return np.array(negs, dtype=np.int64)

    n_train_neg = int(len(train_pos) * neg_ratio)
    n_val_neg   = int(len(val_pos)   * neg_ratio)
    n_test_neg  = int(len(test_pos)  * neg_ratio)

    train_neg = sample_negatives(train_pos, n_train_neg)
    val_neg   = sample_negatives(val_pos,   n_val_neg)
    test_neg  = sample_negatives(test_pos,  n_test_neg)

    to_t = lambda lst: torch.tensor(lst, dtype=torch.long) if len(lst) > 0 else torch.zeros(0, 3, dtype=torch.long)

    return SplitData(
        train_pos=to_t(train_pos), train_neg=to_t(train_neg),
        val_pos=to_t(val_pos),     val_neg=to_t(val_neg),
        test_pos=to_t(test_pos),   test_neg=to_t(test_neg),
    )


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader-compatible batch iterator
# ──────────────────────────────────────────────────────────────────────────────

class DrugPairDataset(torch.utils.data.Dataset):
    """
    Returns (drug_u, drug_v, se_idx, label) tuples.
    Concatenates positives (label=1) and negatives (label=0).
    """

    def __init__(self, pos: Tensor, neg: Tensor):
        if pos.size(0) > 0 and neg.size(0) > 0:
            labels_pos = torch.ones(pos.size(0), 1, dtype=torch.float)
            labels_neg = torch.zeros(neg.size(0), 1, dtype=torch.float)
            self.data = torch.cat([
                torch.cat([pos, labels_pos], dim=1),
                torch.cat([neg, labels_neg], dim=1),
            ], dim=0)
        elif pos.size(0) > 0:
            self.data = torch.cat([pos, torch.ones(pos.size(0), 1)], dim=1)
        else:
            self.data = torch.cat([neg, torch.zeros(neg.size(0), 1)], dim=1)

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        row = self.data[idx]
        return row[0].long(), row[1].long(), row[2].long(), row[3]

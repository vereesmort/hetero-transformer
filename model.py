"""
Bio-DECAGON HGT Model
=====================
Heterogeneous Graph Transformer (HGT) for drug combination side effect prediction.

Novelties over DECAGON (Zitnik et al. 2018):
  1. Type-aware multi-head attention (HGT) instead of relation-GCN
  2. Metapath Drug->Protein->Drug aggregation for shared-target signal
  3. Mono side effect bag-of-words initialises drug node features (no combo leakage)
  4. Per-SE relation matrix R_r learned jointly (same decoder principle, better encoder)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# 1. HGT Layer
# ──────────────────────────────────────────────────────────────────────────────

class HGTLayer(nn.Module):
    """
    One Heterogeneous Graph Transformer layer.

    Supports node types: 'drug', 'protein'
    Supports edge types: ('drug','targets','protein'), ('protein','ppi','protein'),
                         ('protein','targeted_by','drug')  [reverse]

    Each head computes:
        Attn(u->v) = softmax( (K_tau(u) · mu_<src,e,dst> · Q_tau(v)) / sqrt(d_head) )
        Msg(u->v)  = V_tau(u) · W_<src,e,dst>

    References:
        Hu et al. "Heterogeneous Graph Transformer" (WWW 2020)
    """

    def __init__(self, hidden_dim: int, num_heads: int, num_node_types: int = 2,
                 num_edge_types: int = 3, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.d_head = hidden_dim // num_heads
        self.dropout = dropout

        # Per-node-type linear projections (K, Q, V)
        # 0 = drug, 1 = protein
        self.W_k = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False)
                                   for _ in range(num_node_types)])
        self.W_q = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False)
                                   for _ in range(num_node_types)])
        self.W_v = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False)
                                   for _ in range(num_node_types)])

        # Per-edge-type relation biases for attention (mu) and message (W_msg)
        # 0 = drug->targets->protein
        # 1 = protein->ppi->protein
        # 2 = protein->targeted_by->drug  (reverse of 0)
        self.mu = nn.Parameter(torch.ones(num_edge_types, num_heads))  # attention scaling
        self.W_msg = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False)
                                     for _ in range(num_edge_types)])

        # Output projection per destination node type
        self.W_out = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim)
                                     for _ in range(num_node_types)])
        self.layer_norm = nn.ModuleList([nn.LayerNorm(hidden_dim)
                                          for _ in range(num_node_types)])

    def forward(
        self,
        x_drug: Tensor,            # (N_d, H)
        x_prot: Tensor,            # (N_p, H)
        edge_index_dp: Tensor,     # (2, E_dp)  drug->protein (targets)
        edge_index_pp: Tensor,     # (2, E_pp)  protein->protein (PPI)
    ) -> Tuple[Tensor, Tensor]:
        """
        Returns updated (x_drug, x_prot).
        """
        N_d, N_p = x_drug.size(0), x_prot.size(0)
        H, n_h, d_h = self.hidden_dim, self.num_heads, self.d_head

        def split_heads(t):
            return t.view(t.size(0), n_h, d_h)

        # ── Project all nodes ──────────────────────────────────────────────
        K_drug = split_heads(self.W_k[0](x_drug))   # (N_d, n_h, d_h)
        Q_drug = split_heads(self.W_q[0](x_drug))
        V_drug = split_heads(self.W_v[0](x_drug))

        K_prot = split_heads(self.W_k[1](x_prot))   # (N_p, n_h, d_h)
        Q_prot = split_heads(self.W_q[1](x_prot))
        V_prot = split_heads(self.W_v[1](x_prot))

        # ── Helper: sparse attention aggregation ──────────────────────────
        def aggregate(src_K, dst_Q, src_V, edge_index, edge_type_idx,
                       N_dst, x_dst_orig, dst_type_idx):
            """
            edge_index: (2, E)  row=src, col=dst
            Returns aggregated messages of shape (N_dst, H)
            """
            src_idx, dst_idx = edge_index[0], edge_index[1]
            if src_idx.numel() == 0:
                return torch.zeros(N_dst, H, device=x_drug.device)

            # attention scores
            k = src_K[src_idx]      # (E, n_h, d_h)
            q = dst_Q[dst_idx]      # (E, n_h, d_h)
            scale = self.mu[edge_type_idx].unsqueeze(0) / (d_h ** 0.5)  # (1, n_h)
            attn = (k * q).sum(-1) * scale.unsqueeze(-1).squeeze(-1)     # (E, n_h)

            # softmax per destination node
            # Use scatter softmax manually
            attn_exp = torch.exp(attn - attn.max())  # numerical stability
            denom = torch.zeros(N_dst, n_h, device=attn.device)
            denom.scatter_add_(0, dst_idx.unsqueeze(1).expand_as(attn_exp), attn_exp)
            denom = denom[dst_idx].clamp(min=1e-9)
            attn_norm = attn_exp / denom                                   # (E, n_h)

            # messages (per edge type transformation on source V)
            msg_src = split_heads(self.W_msg[edge_type_idx](
                src_V[src_idx].reshape(-1, H)))                            # (E, n_h, d_h)
            weighted = (msg_src * attn_norm.unsqueeze(-1))                 # (E, n_h, d_h)
            weighted_flat = weighted.reshape(-1, H)                        # (E, H)

            agg = torch.zeros(N_dst, H, device=x_drug.device)
            agg.scatter_add_(0, dst_idx.unsqueeze(1).expand(-1, H), weighted_flat)

            # residual + layer norm
            out = self.W_out[dst_type_idx](agg)
            out = F.dropout(out, p=self.dropout, training=self.training)
            return self.layer_norm[dst_type_idx](out + x_dst_orig)

        # ── Edge type 0: drug -> protein (targets) ─────────────────────────
        prot_from_drug = aggregate(
            K_drug, Q_prot, V_drug,
            edge_index_dp, edge_type_idx=0,
            N_dst=N_p, x_dst_orig=x_prot, dst_type_idx=1)

        # ── Edge type 2: protein -> drug (targeted_by, reverse of targets) ──
        # Flip edge_index_dp
        edge_index_pd = edge_index_dp[[1, 0]]
        drug_from_prot = aggregate(
            K_prot, Q_drug, V_prot,
            edge_index_pd, edge_type_idx=2,
            N_dst=N_d, x_dst_orig=x_drug, dst_type_idx=0)

        # ── Edge type 1: protein -> protein (PPI) ─────────────────────────
        prot_from_prot = aggregate(
            K_prot, Q_prot, V_prot,
            edge_index_pp, edge_type_idx=1,
            N_dst=N_p, x_dst_orig=x_prot, dst_type_idx=1)

        # Combine protein updates (mean)
        x_prot_new = (prot_from_drug + prot_from_prot) / 2.0
        x_drug_new = drug_from_prot

        return x_drug_new, x_prot_new


# ──────────────────────────────────────────────────────────────────────────────
# 2. Metapath Drug->Protein->Drug Aggregation
# ──────────────────────────────────────────────────────────────────────────────

class MetapathDPDAggregation(nn.Module):
    """
    Computes a Drug->Protein->Drug message:
      For each drug u, gather all proteins it targets,
      then gather all other drugs targeting those proteins,
      then mean-pool their embeddings and linearly project.

    This is biologically meaningful: drugs sharing targets have related mechanisms
    and are more likely to interact pharmacologically.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x_drug: Tensor,         # (N_d, H)
        x_prot: Tensor,         # (N_p, H)
        edge_index_dp: Tensor,  # (2, E)  drug->protein
    ) -> Tensor:
        """Returns updated drug embeddings of shape (N_d, H)."""
        N_d, H = x_drug.size()
        src_d, dst_p = edge_index_dp[0], edge_index_dp[1]

        if src_d.numel() == 0:
            return x_drug

        # Step 1: drug -> protein (mean pool proteins for each drug)
        prot_agg = torch.zeros(N_d, H, device=x_drug.device)
        prot_cnt = torch.zeros(N_d, 1, device=x_drug.device)
        prot_agg.scatter_add_(0, src_d.unsqueeze(1).expand(-1, H), x_prot[dst_p])
        prot_cnt.scatter_add_(0, src_d.unsqueeze(1), torch.ones(src_d.size(0), 1, device=x_drug.device))
        prot_cnt = prot_cnt.clamp(min=1)
        prot_agg = prot_agg / prot_cnt    # (N_d, H) — mean protein neighbourhood

        # Step 2: protein -> drug (reverse pass: gather co-targeting drugs)
        # For each protein p, get mean drug embedding of drugs that target p
        drug_agg_on_prot = torch.zeros(x_prot.size(0), H, device=x_drug.device)
        drug_cnt_prot = torch.zeros(x_prot.size(0), 1, device=x_drug.device)
        drug_agg_on_prot.scatter_add_(0, dst_p.unsqueeze(1).expand(-1, H), x_drug[src_d])
        drug_cnt_prot.scatter_add_(0, dst_p.unsqueeze(1), torch.ones(dst_p.size(0), 1, device=x_drug.device))
        drug_cnt_prot = drug_cnt_prot.clamp(min=1)
        drug_agg_on_prot = drug_agg_on_prot / drug_cnt_prot   # (N_p, H)

        # Step 3: pool co-drug signal back to drug nodes
        codrug_agg = torch.zeros(N_d, H, device=x_drug.device)
        codrug_cnt = torch.zeros(N_d, 1, device=x_drug.device)
        codrug_agg.scatter_add_(0, src_d.unsqueeze(1).expand(-1, H), drug_agg_on_prot[dst_p])
        codrug_cnt.scatter_add_(0, src_d.unsqueeze(1), torch.ones(src_d.size(0), 1, device=x_drug.device))
        codrug_cnt = codrug_cnt.clamp(min=1)
        codrug_agg = codrug_agg / codrug_cnt   # (N_d, H)

        # Concat original + co-drug signal and project
        combined = torch.cat([x_drug, codrug_agg], dim=-1)   # (N_d, 2H)
        out = self.proj(combined)
        return self.norm(out + x_drug)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Per-SE Bilinear Decoder
# ──────────────────────────────────────────────────────────────────────────────

class PolypharmacyDecoder(nn.Module):
    """
    For each side effect r, score a drug pair (u, v) as:
        score_r(u,v) = sigmoid( h_u · R_r · h_v )

    where R_r is a (hidden_dim x hidden_dim) diagonal matrix for efficiency
    (following DECAGON's formulation, using full diagonal to keep it tractable).

    With 964 side effects and hidden_dim=128, diagonal R_r = 964 * 128 = ~123k params.
    Full R_r would be 964 * 128^2 = ~15.8M params — too large.
    """

    def __init__(self, num_side_effects: int, hidden_dim: int):
        super().__init__()
        self.num_side_effects = num_side_effects
        self.hidden_dim = hidden_dim

        # Diagonal of R_r per side effect: (num_se, hidden_dim)
        self.R_diag = nn.Parameter(
            torch.empty(num_side_effects, hidden_dim)
        )
        nn.init.xavier_uniform_(self.R_diag.unsqueeze(0)).squeeze(0)

        # Optional: per-SE bias
        self.bias = nn.Parameter(torch.zeros(num_side_effects))

    def forward(
        self,
        h_u: Tensor,    # (B, H) — drug 1 embeddings for B pairs
        h_v: Tensor,    # (B, H) — drug 2 embeddings for B pairs
        se_idx: Tensor, # (B,)   — side effect index for each pair
    ) -> Tensor:
        """
        Returns logits of shape (B,).
        """
        # R_r is diagonal: h_u · diag(R_r) · h_v = sum(h_u * R_r * h_v, dim=-1)
        R = self.R_diag[se_idx]             # (B, H)
        score = (h_u * R * h_v).sum(-1)     # (B,)
        score = score + self.bias[se_idx]   # (B,)
        return score

    def forward_all_se(
        self,
        h_u: Tensor,    # (B, H)
        h_v: Tensor,    # (B, H)
    ) -> Tensor:
        """
        Returns logits for ALL side effects: shape (B, num_se).
        Useful for full inference / AUROC computation.
        """
        # h_u * R_diag: (B, H) x (num_se, H) -> (B, num_se, H)
        h_u_exp = h_u.unsqueeze(1)      # (B, 1, H)
        h_v_exp = h_v.unsqueeze(1)      # (B, 1, H)
        R = self.R_diag.unsqueeze(0)    # (1, num_se, H)
        scores = (h_u_exp * R * h_v_exp).sum(-1)  # (B, num_se)
        scores = scores + self.bias.unsqueeze(0)   # (B, num_se)
        return scores


# ──────────────────────────────────────────────────────────────────────────────
# 4. Full Model
# ──────────────────────────────────────────────────────────────────────────────

class DecagonHGT(nn.Module):
    """
    Full model combining:
      - Input feature projection (drug: mono SE bow, protein: degree features)
      - L x HGT layers
      - Metapath D->P->D aggregation
      - Per-SE bilinear decoder
    """

    def __init__(
        self,
        num_drugs: int,
        num_proteins: int,
        num_mono_se: int,         # size of mono side effect vocab
        num_combo_se: int,        # 964
        drug_feat_dim: int,       # input feature dim for drugs (mono SE bow dim)
        prot_feat_dim: int,       # input feature dim for proteins (degree/one-hot)
        hidden_dim: int = 128,
        num_hgt_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_metapath: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_metapath = use_metapath

        # Input projections
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_feat_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.prot_proj = nn.Sequential(
            nn.Linear(prot_feat_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # HGT layers
        self.hgt_layers = nn.ModuleList([
            HGTLayer(hidden_dim, num_heads, dropout=dropout)
            for _ in range(num_hgt_layers)
        ])

        # Metapath aggregation
        if use_metapath:
            self.metapath = MetapathDPDAggregation(hidden_dim)

        # Decoder
        self.decoder = PolypharmacyDecoder(num_combo_se, hidden_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(
        self,
        drug_feat: Tensor,          # (N_d, drug_feat_dim)
        prot_feat: Tensor,          # (N_p, prot_feat_dim)
        edge_index_dp: Tensor,      # (2, E_dp)
        edge_index_pp: Tensor,      # (2, E_pp)
    ) -> Tuple[Tensor, Tensor]:
        """Run encoder, return (drug_emb, prot_emb)."""
        x_drug = self.drug_proj(drug_feat)
        x_prot = self.prot_proj(prot_feat)

        for layer in self.hgt_layers:
            x_drug, x_prot = layer(x_drug, x_prot, edge_index_dp, edge_index_pp)

        if self.use_metapath:
            x_drug = self.metapath(x_drug, x_prot, edge_index_dp)

        return x_drug, x_prot

    def forward(
        self,
        drug_feat: Tensor,
        prot_feat: Tensor,
        edge_index_dp: Tensor,
        edge_index_pp: Tensor,
        drug_pair_u: Tensor,        # (B,) drug indices
        drug_pair_v: Tensor,        # (B,) drug indices
        se_idx: Tensor,             # (B,) side effect indices
    ) -> Tensor:
        """
        Returns logits of shape (B,) for binary classification.
        """
        x_drug, _ = self.encode(drug_feat, prot_feat, edge_index_dp, edge_index_pp)
        h_u = x_drug[drug_pair_u]
        h_v = x_drug[drug_pair_v]
        return self.decoder(h_u, h_v, se_idx)

    def predict_all_se(
        self,
        drug_feat: Tensor,
        prot_feat: Tensor,
        edge_index_dp: Tensor,
        edge_index_pp: Tensor,
        drug_pair_u: Tensor,
        drug_pair_v: Tensor,
    ) -> Tensor:
        """Returns (B, num_se) logits for all side effects."""
        x_drug, _ = self.encode(drug_feat, prot_feat, edge_index_dp, edge_index_pp)
        h_u = x_drug[drug_pair_u]
        h_v = x_drug[drug_pair_v]
        return self.decoder.forward_all_se(h_u, h_v)

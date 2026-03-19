"""
Training and evaluation for Bio-DECAGON HGT.

Metrics:
  - AUROC per side effect (primary metric, as in DECAGON paper)
  - Average Precision (AP) per SE
  - Macro-averaged AUROC and AP across all 964 SEs
  - Binary F1 at threshold=0.5

Loss:
  - Binary Cross Entropy with positive class weighting to handle imbalance
  - Computed per (drug_u, drug_v, se_idx) triplet
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from typing import Dict, Optional
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from model import DecagonHGT
from data import GraphData, SplitData, DrugPairDataset


# ──────────────────────────────────────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────────────────────────────────────

class Config:
    # Model
    hidden_dim: int = 128
    num_hgt_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    use_metapath: bool = True

    # Training
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 4096
    max_epochs: int = 100
    patience: int = 10           # early stopping
    pos_weight: float = 5.0      # BCE positive class weight (class imbalance)

    # Gradient clipping
    grad_clip: float = 1.0

    # Device
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Checkpointing
    save_dir: str = './checkpoints'

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(self, model: DecagonHGT, graph: GraphData,
                 splits: SplitData, cfg: Config):
        self.model = model.to(cfg.device)
        self.cfg = cfg

        # Move graph tensors to device
        self.drug_feat = graph.drug_feat.to(cfg.device)
        self.prot_feat = graph.prot_feat.to(cfg.device)
        self.edge_index_dp = graph.edge_index_dp.to(cfg.device)
        self.edge_index_pp = graph.edge_index_pp.to(cfg.device)

        # Datasets
        self.train_ds = DrugPairDataset(splits.train_pos, splits.train_neg)
        self.val_ds   = DrugPairDataset(splits.val_pos,   splits.val_neg)
        self.test_ds  = DrugPairDataset(splits.test_pos,  splits.test_neg)

        self.train_loader = torch.utils.data.DataLoader(
            self.train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=0, pin_memory=(cfg.device == 'cuda'))
        self.val_loader = torch.utils.data.DataLoader(
            self.val_ds, batch_size=cfg.batch_size * 4, shuffle=False, num_workers=0)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_ds, batch_size=cfg.batch_size * 4, shuffle=False, num_workers=0)

        self.optimizer = optim.AdamW(model.parameters(),
                                      lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.max_epochs, eta_min=cfg.lr * 0.01)

        pos_w = torch.tensor([cfg.pos_weight], device=cfg.device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        self.best_val_auroc = 0.0
        self.patience_counter = 0
        self.history: Dict = {'train_loss': [], 'val_auroc': [], 'val_ap': []}

        os.makedirs(cfg.save_dir, exist_ok=True)

    def _forward_pass(self, batch):
        u, v, r, labels = [x.to(self.cfg.device) for x in batch]
        logits = self.model(
            self.drug_feat, self.prot_feat,
            self.edge_index_dp, self.edge_index_pp,
            u, v, r)
        loss = self.criterion(logits, labels.float())
        return loss, logits.detach(), labels.detach()

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            loss, _, _ = self._forward_pass(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            total_loss += loss.item() * batch[0].size(0)
        return total_loss / len(self.train_ds)

    @torch.no_grad()
    def evaluate(self, loader) -> Dict:
        """
        Compute AUROC and AP per side effect, then macro-average.
        Returns dict with scalar metrics.
        """
        self.model.eval()
        all_logits, all_labels, all_se = [], [], []
        for batch in loader:
            u, v, r, labels = [x.to(self.cfg.device) for x in batch]
            logits = self.model(
                self.drug_feat, self.prot_feat,
                self.edge_index_dp, self.edge_index_pp,
                u, v, r)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_se.append(r.cpu().numpy())

        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        all_se = np.concatenate(all_se)
        all_probs = 1 / (1 + np.exp(-all_logits))  # sigmoid

        # Per-SE metrics
        num_se = self.model.decoder.num_side_effects
        aurocs, aps = [], []
        for se_idx in range(num_se):
            mask = all_se == se_idx
            if mask.sum() < 2 or all_labels[mask].sum() == 0:
                continue
            y_true = all_labels[mask]
            y_score = all_probs[mask]
            if len(np.unique(y_true)) < 2:
                continue
            aurocs.append(roc_auc_score(y_true, y_score))
            aps.append(average_precision_score(y_true, y_score))

        pred_labels = (all_probs > 0.5).astype(float)
        f1 = f1_score(all_labels, pred_labels, zero_division=0)

        return {
            'auroc': np.mean(aurocs) if aurocs else 0.0,
            'ap': np.mean(aps) if aps else 0.0,
            'f1': f1,
            'n_se_evaluated': len(aurocs),
        }

    def train(self, verbose: bool = True):
        def vprint(*a):
            if verbose: print(*a)

        vprint(f"Training on {self.cfg.device}")
        vprint(f"  Train: {len(self.train_ds)}, Val: {len(self.val_ds)}, Test: {len(self.test_ds)}")

        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch()
            self.scheduler.step()

            val_metrics = self.evaluate(self.val_loader)
            val_auroc = val_metrics['auroc']

            self.history['train_loss'].append(train_loss)
            self.history['val_auroc'].append(val_auroc)
            self.history['val_ap'].append(val_metrics['ap'])

            elapsed = time.time() - t0
            vprint(f"Epoch {epoch:3d}/{self.cfg.max_epochs} | "
                   f"Loss: {train_loss:.4f} | "
                   f"Val AUROC: {val_auroc:.4f} | "
                   f"Val AP: {val_metrics['ap']:.4f} | "
                   f"F1: {val_metrics['f1']:.4f} | "
                   f"{elapsed:.1f}s")

            # Checkpointing
            if val_auroc > self.best_val_auroc:
                self.best_val_auroc = val_auroc
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_auroc)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.cfg.patience:
                    vprint(f"Early stopping at epoch {epoch}")
                    break

        # Load best and evaluate on test set
        self._load_best_checkpoint()
        test_metrics = self.evaluate(self.test_loader)
        vprint("\n── Test Results ──────────────────────────────")
        vprint(f"  AUROC:  {test_metrics['auroc']:.4f}")
        vprint(f"  AP:     {test_metrics['ap']:.4f}")
        vprint(f"  F1:     {test_metrics['f1']:.4f}")
        vprint(f"  SEs evaluated: {test_metrics['n_se_evaluated']}")

        self.history['test'] = test_metrics
        return self.history

    def _save_checkpoint(self, epoch: int, val_auroc: float):
        path = os.path.join(self.cfg.save_dir, 'best_model.pt')
        torch.save({
            'epoch': epoch,
            'val_auroc': val_auroc,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
        }, path)

    def _load_best_checkpoint(self):
        path = os.path.join(self.cfg.save_dir, 'best_model.pt')
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.cfg.device)
            self.model.load_state_dict(ckpt['model_state'])

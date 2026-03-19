"""
Main entry point for Bio-DECAGON HGT training.

Usage:
    python main.py \
        --mono   /path/to/bio-decagon-mono.csv \
        --ppi    /path/to/bio-decagon-ppi.csv \
        --targets /path/to/bio-decagon-targets.csv \
        --combo  /path/to/bio-decagon-combo.csv \
        [--hidden_dim 128] [--layers 2] [--heads 4] [--epochs 100] \
        [--batch_size 4096] [--lr 1e-3] [--no_metapath] [--seed 42]

If --combo is omitted, the script runs in dry-run mode (graph only,
no training) — useful to verify data loading.
"""

import argparse
import json
import os
import torch

from data import load_graph, build_splits
from model import DecagonHGT
from train import Trainer, Config


def parse_args():
    p = argparse.ArgumentParser(description="Bio-DECAGON HGT")
    p.add_argument('--mono',    required=True)
    p.add_argument('--ppi',     required=True)
    p.add_argument('--targets', required=True)
    p.add_argument('--combo',   default=None)

    p.add_argument('--hidden_dim',    type=int,   default=128)
    p.add_argument('--layers',        type=int,   default=2)
    p.add_argument('--heads',         type=int,   default=4)
    p.add_argument('--dropout',       type=float, default=0.1)
    p.add_argument('--no_metapath',   action='store_true')

    p.add_argument('--epochs',        type=int,   default=100)
    p.add_argument('--batch_size',    type=int,   default=4096)
    p.add_argument('--lr',            type=float, default=1e-3)
    p.add_argument('--weight_decay',  type=float, default=1e-5)
    p.add_argument('--pos_weight',    type=float, default=5.0)
    p.add_argument('--patience',      type=int,   default=10)
    p.add_argument('--neg_ratio',     type=float, default=1.0)
    p.add_argument('--hard_neg_ratio',type=float, default=0.5)

    p.add_argument('--min_se_freq',   type=int,   default=500)
    p.add_argument('--seed',          type=int,   default=42)
    p.add_argument('--save_dir',      type=str,   default='./checkpoints')
    p.add_argument('--device',        type=str,   default='auto')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n── Loading graph data ────────────────────────────────────────")
    graph, combo_df = load_graph(
        mono_path=args.mono,
        ppi_path=args.ppi,
        targets_path=args.targets,
        combo_path=args.combo,
        min_combo_se_freq=args.min_se_freq,
        verbose=True,
    )

    print(f"\nGraph summary:")
    print(f"  Drugs:           {graph.num_drugs}")
    print(f"  Proteins:        {graph.num_proteins}")
    print(f"  Combo SEs:       {graph.num_combo_se}")
    print(f"  Mono SEs:        {graph.num_mono_se}")
    print(f"  Drug feat dim:   {graph.drug_feat.size(1)}")
    print(f"  Prot feat dim:   {graph.prot_feat.size(1)}")
    print(f"  D->P edges:      {graph.edge_index_dp.size(1)}")
    print(f"  P->P edges:      {graph.edge_index_pp.size(1)}")

    if combo_df is None or len(combo_df) == 0:
        print("\nNo combo data provided or found. Exiting after graph build.")
        return

    # ── Splits ────────────────────────────────────────────────────────────
    print("\n── Building train/val/test splits ────────────────────────────")
    splits = build_splits(
        graph, combo_df,
        val_ratio=0.1,
        test_ratio=0.1,
        neg_ratio=args.neg_ratio,
        hard_neg_ratio=args.hard_neg_ratio,
        seed=args.seed,
    )
    print(f"  Train pos/neg: {splits.train_pos.size(0)} / {splits.train_neg.size(0)}")
    print(f"  Val   pos/neg: {splits.val_pos.size(0)}   / {splits.val_neg.size(0)}")
    print(f"  Test  pos/neg: {splits.test_pos.size(0)}  / {splits.test_neg.size(0)}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n── Building model ────────────────────────────────────────────")
    model = DecagonHGT(
        num_drugs=graph.num_drugs,
        num_proteins=graph.num_proteins,
        num_mono_se=graph.num_mono_se,
        num_combo_se=graph.num_combo_se,
        drug_feat_dim=graph.drug_feat.size(1),
        prot_feat_dim=graph.prot_feat.size(1),
        hidden_dim=args.hidden_dim,
        num_hgt_layers=args.layers,
        num_heads=args.heads,
        dropout=args.dropout,
        use_metapath=not args.no_metapath,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  HGT layers: {args.layers}, heads: {args.heads}, hidden: {args.hidden_dim}")
    print(f"  Metapath D->P->D: {'yes' if not args.no_metapath else 'no'}")

    # ── Train ─────────────────────────────────────────────────────────────
    cfg = Config(
        hidden_dim=args.hidden_dim,
        num_hgt_layers=args.layers,
        num_heads=args.heads,
        dropout=args.dropout,
        use_metapath=not args.no_metapath,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        pos_weight=args.pos_weight,
        device=device,
        save_dir=args.save_dir,
    )

    print("\n── Training ──────────────────────────────────────────────────")
    trainer = Trainer(model, graph, splits, cfg)
    history = trainer.train(verbose=True)

    # Save history
    history_path = os.path.join(args.save_dir, 'history.json')
    with open(history_path, 'w') as f:
        # Convert numpy floats for JSON serialisation
        def convert(obj):
            if isinstance(obj, (float, int)):
                return obj
            if hasattr(obj, 'item'):
                return obj.item()
            return obj

        json.dump({k: [convert(x) for x in v] if isinstance(v, list) else convert(v)
                   for k, v in history.items()}, f, indent=2)
    print(f"\nHistory saved to {history_path}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Step 1 — Rank transmitter sites with the trained Coverage UNet.

Loads runs/full_unet_v1/unet_best.pt, scores all 80 TX for one map,
prints top-k. No API / UI / VLM yet.

Example:
  python rank_sites.py --map-id 0
  python rank_sites.py --map-id 0 --top-k 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from train_unet_hpc import (
    BASE_CH,
    NUM_TX,
    CoverageUNet,
    coverage_score,
    load_antennas,
    load_gray,
    building_path,
    predict_coverage,
    rank_map,
)


def load_model(ckpt_path: Path, device: torch.device) -> CoverageUNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or {}
    base_ch = int(cfg.get("base_ch", BASE_CH))
    model = CoverageUNet(base=base_ch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    epoch = ckpt.get("epoch", "?")
    val_l1 = ckpt.get("val_l1", None)
    print(f"[model] loaded {ckpt_path}")
    print(f"[model] epoch={epoch}  base_ch={base_ch}  device={device}")
    if val_l1 is not None:
        print(f"[model] checkpoint val_l1={val_l1:.4f}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank TX sites with Coverage UNet")
    parser.add_argument("--map-id", type=int, default=0, help="RadioMapSeer map id")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("RadioMapSeer"),
        help="Path to RadioMapSeer root",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/full_unet_v1/unet_best.pt"),
        help="Path to unet_best.pt",
    )
    parser.add_argument("--top-k", type=int, default=5, help="How many top TX to print")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data_root = args.data_root.resolve()
    ckpt_path = args.checkpoint.resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    bldg = building_path(data_root, args.map_id)
    if not bldg.exists():
        raise FileNotFoundError(f"Building map not found: {bldg}")

    model = load_model(ckpt_path, device)

    print(f"[rank] map_id={args.map_id}  scoring {NUM_TX} TX ...")
    t0 = time.time()
    pred_scores, order = rank_map(model, data_root, args.map_id, device)
    elapsed = time.time() - t0

    buildings = load_gray(bldg)
    txs = load_antennas(data_root, args.map_id)

    # Optional: also show predicted coverage image score for best TX already in pred_scores
    k = max(1, min(args.top_k, NUM_TX))
    print(f"[rank] done in {elapsed:.1f}s")
    print(f"[rank] top {k} TX for map {args.map_id}:")
    print(f"{'rank':>4}  {'tx':>4}  {'score%':>8}  {'x':>5}  {'y':>5}")
    for r, tid in enumerate(order[:k], start=1):
        tid = int(tid)
        x, y = txs[tid]
        print(
            f"{r:4d}  {tid:4d}  {pred_scores[tid]:8.2f}  {int(x):5d}  {int(y):5d}"
        )

    best = int(order[0])
    print()
    print(f"[best] TX {best} @ ({int(txs[best][0])}, {int(txs[best][1])})  "
          f"pred_coverage={pred_scores[best]:.2f}%")

    # Quick sanity: regenerate overlay for best TX (same path API/UI will use later)
    pred = predict_coverage(model, data_root, args.map_id, best, device)
    score_check = coverage_score(pred, buildings)
    print(f"[check] re-scored best TX coverage={score_check:.2f}%  "
          f"(buildings free pixels used)")
    print("[done] Step 1 OK — ranking works. Next step will be the API.")


if __name__ == "__main__":
    main()

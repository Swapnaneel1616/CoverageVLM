#!/usr/bin/env python3
"""
Step 1 / 1.5 — Rank transmitter sites with the trained Coverage UNet.

Step 1:   load unet_best.pt, score all 80 TX, print top-k
Step 1.5: --compare-gt vs scores.npy + optional softer scoring

Examples:
  python rank_sites.py --map-id 0
  python rank_sites.py --map-id 0 --compare-gt
  python rank_sites.py --map-id 0 --compare-gt --score-mode continuous
  python rank_sites.py --map-id 0 --compare-gt --pred-thr 80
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
    THR,
    CoverageUNet,
    coverage_score,
    load_antennas,
    load_gray,
    building_path,
    predict_coverage,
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


def continuous_score(coverage_img: np.ndarray, buildings_img: np.ndarray) -> float:
    """Mean predicted gain (0-255) on free pixels, reported as % of 255."""
    free = buildings_img < 128
    if free.sum() == 0:
        return 0.0
    return float(100.0 * coverage_img[free].mean() / 255.0)


def score_pred(
    pred: np.ndarray,
    buildings: np.ndarray,
    score_mode: str,
    pred_thr: float,
) -> float:
    if score_mode == "continuous":
        return continuous_score(pred, buildings)
    return coverage_score(pred, buildings, thr=pred_thr)


@torch.no_grad()
def rank_map_scored(
    model,
    root: Path,
    map_id: int,
    device,
    score_mode: str,
    pred_thr: float,
):
    buildings = load_gray(building_path(root, map_id))
    pred_scores = np.zeros(NUM_TX, dtype=np.float32)
    for t in range(NUM_TX):
        pred = predict_coverage(model, root, map_id, t, device)
        pred_scores[t] = score_pred(pred, buildings, score_mode, pred_thr)
    order = np.argsort(-pred_scores)
    return pred_scores, order


def gt_rank_of(gt_scores: np.ndarray, tx_id: int) -> int:
    """1 = best GT coverage on this map."""
    s = float(gt_scores[tx_id])
    return 1 + int(np.sum(gt_scores > s))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank TX sites with Coverage UNet (+ optional GT compare)"
    )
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
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("runs/full_unet_v1/labels/scores.npy"),
        help="GT scores.npy for --compare-gt",
    )
    parser.add_argument("--top-k", type=int, default=5, help="How many top TX to print")
    parser.add_argument(
        "--compare-gt",
        action="store_true",
        help="Compare UNet ranking to ground-truth scores.npy",
    )
    parser.add_argument(
        "--score-mode",
        type=str,
        default="hard",
        choices=["hard", "continuous"],
        help="hard = %% pixels >= thr; continuous = mean gain on free pixels",
    )
    parser.add_argument(
        "--pred-thr",
        type=float,
        default=float(THR),
        help="Threshold for hard scoring on UNet predictions (GT labels stay at 100)",
    )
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
    labels_path = args.labels.resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    bldg = building_path(data_root, args.map_id)
    if not bldg.exists():
        raise FileNotFoundError(f"Building map not found: {bldg}")

    gt = None
    if args.compare_gt:
        if not labels_path.exists():
            raise FileNotFoundError(
                f"GT labels not found: {labels_path}\n"
                "Pass --labels path/to/scores.npy or copy runs/full_unet_v1/labels/"
            )
        gt_all = np.load(labels_path)
        if args.map_id < 0 or args.map_id >= gt_all.shape[0]:
            raise IndexError(f"map-id {args.map_id} out of range for {gt_all.shape}")
        gt = gt_all[args.map_id].astype(np.float64)
        print(f"[gt] loaded {labels_path}  map {args.map_id}")

    model = load_model(ckpt_path, device)

    mode_note = (
        f"continuous (mean gain %)"
        if args.score_mode == "continuous"
        else f"hard thr={args.pred_thr:g}"
    )
    print(f"[rank] map_id={args.map_id}  scoring {NUM_TX} TX  mode={mode_note} ...")
    t0 = time.time()
    pred_scores, order = rank_map_scored(
        model,
        data_root,
        args.map_id,
        device,
        args.score_mode,
        args.pred_thr,
    )
    elapsed = time.time() - t0

    txs = load_antennas(data_root, args.map_id)
    k = max(1, min(args.top_k, NUM_TX))

    print(f"[rank] done in {elapsed:.1f}s")
    print(f"[rank] top {k} TX for map {args.map_id}:")

    if gt is not None:
        print(
            f"{'rank':>4}  {'tx':>4}  {'pred%':>8}  {'gt%':>8}  {'gt_rank':>7}  "
            f"{'x':>5}  {'y':>5}"
        )
        for r, tid in enumerate(order[:k], start=1):
            tid = int(tid)
            x, y = txs[tid]
            print(
                f"{r:4d}  {tid:4d}  {pred_scores[tid]:8.2f}  {gt[tid]:8.2f}  "
                f"{gt_rank_of(gt, tid):7d}  {int(x):5d}  {int(y):5d}"
            )
    else:
        print(f"{'rank':>4}  {'tx':>4}  {'pred%':>8}  {'x':>5}  {'y':>5}")
        for r, tid in enumerate(order[:k], start=1):
            tid = int(tid)
            x, y = txs[tid]
            print(
                f"{r:4d}  {tid:4d}  {pred_scores[tid]:8.2f}  {int(x):5d}  {int(y):5d}"
            )

    best = int(order[0])
    print()
    print(
        f"[unet-best] TX {best} @ ({int(txs[best][0])}, {int(txs[best][1])})  "
        f"pred={pred_scores[best]:.2f}%"
    )

    if gt is not None:
        oracle = int(np.nanargmax(gt))
        oracle_gt = float(gt[oracle])
        # Where does the true best sit in the UNet ordering?
        unet_rank_of_oracle = 1 + int(np.where(order == oracle)[0][0])
        unet_top_gt = float(gt[best])
        unet_top_gt_rank = gt_rank_of(gt, best)
        pct_of_oracle = 100.0 * unet_top_gt / max(oracle_gt, 1e-6)

        print(
            f"[oracle]    TX {oracle} @ ({int(txs[oracle][0])}, {int(txs[oracle][1])})  "
            f"gt={oracle_gt:.2f}%"
        )
        print()
        print("[compare]")
        print(f"  UNet #1 TX {best}:  GT coverage={unet_top_gt:.2f}%  "
              f"(GT rank {unet_top_gt_rank}/80)")
        print(f"  Oracle TX {oracle}: sits at UNet rank {unet_rank_of_oracle}/80")
        print(f"  UNet #1 achieves {pct_of_oracle:.1f}% of oracle GT coverage")
        if unet_rank_of_oracle <= 5:
            quality = "strong (oracle in UNet top-5)"
        elif unet_rank_of_oracle <= 20:
            quality = "ok (oracle in UNet top-20)"
        else:
            quality = "weak (oracle outside UNet top-20)"
        print(f"  ranking quality: {quality}")

    print("[done] Step 1.5 — ranking + GT compare ready.")


if __name__ == "__main__":
    main()

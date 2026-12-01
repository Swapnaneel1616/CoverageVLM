#!/usr/bin/env python3
"""
CoverageVLM — Full-dataset Coverage UNet trainer for HPC (ranking-aware).

v2 upgrades:
  - Free-space-weighted L1 (buildings ignored in loss)
  - Optional coverage-% auxiliary loss
  - Periodic ranking metrics on val maps
  - Early-stop / save-best on ranking (pct of oracle) or L1
  - Cosine LR schedule

Recommended max retrain:
  python train_unet_hpc.py \\
    --data-root ./RadioMapSeer \\
    --output-dir ./runs/full_unet_v2_rank \\
    --epochs 80 --batch-size 8 --base-ch 64 --lr 5e-4 \\
    --patience 15 --rank-every 2 --rank-val-maps 12 \\
    --stop-metric rank_pct_opt --cov-loss-weight 0.2

Outputs under --output-dir:
  labels/, unet_best.pt, unet_last.pt, history.json, run_config.json
  eval_test_ranking.json (unless --skip-eval)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Production defaults (full dataset)
# ---------------------------------------------------------------------------
THR = 100
NUM_TX = 80
SEED = 42
GAIN_MODEL = "DPM"
BASE_CH = 64
LR = 5e-4
EPOCHS = 80
BATCH_SIZE = 8
NUM_WORKERS = 4
EARLY_STOP_PATIENCE = 15
LOG_EVERY = 500
COV_LOSS_WEIGHT = 0.2
RANK_EVERY = 2
RANK_VAL_MAPS = 12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_gray(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.float32)


def load_antennas(root: Path, map_id: int):
    with open(root / "antenna" / f"{map_id}.json") as f:
        return json.load(f)


def building_path(root: Path, map_id: int) -> Path:
    return root / "png" / "buildings_complete" / f"{map_id}.png"


def gain_path(root: Path, map_id: int, tx_id: int) -> Path:
    return root / "gain" / GAIN_MODEL / f"{map_id}_{tx_id}.png"


def coverage_score(
    coverage_img: np.ndarray, buildings_img: np.ndarray, thr: int = THR
) -> float:
    free = buildings_img < 128
    good = (coverage_img >= thr) & free
    return float(100.0 * good.sum() / max(int(free.sum()), 1))


def make_tx_channel(h: int, w: int, xy) -> np.ndarray:
    ch = np.zeros((h, w), dtype=np.float32)
    x, y = int(xy[0]), int(xy[1])
    if 0 <= x < w and 0 <= y < h:
        ch[y, x] = 1.0
    return ch


def list_map_ids(root: Path) -> list[int]:
    return sorted(
        int(p.stem) for p in (root / "png" / "buildings_complete").glob("*.png")
    )


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def build_or_load_labels(root: Path, labels_dir: Path, force_rebuild: bool = False):
    labels_dir.mkdir(parents=True, exist_ok=True)
    scores_path = labels_dir / "scores.npy"
    splits_path = labels_dir / "splits.json"
    meta_path = labels_dir / "meta.json"

    map_ids = list_map_ids(root)
    if not map_ids:
        raise FileNotFoundError(f"No maps under {root}/png/buildings_complete")

    if scores_path.exists() and splits_path.exists() and not force_rebuild:
        print(f"[labels] loading existing {scores_path}", flush=True)
        scores = np.load(scores_path)
        with open(splits_path) as f:
            splits = json.load(f)
        return scores, splits, map_ids

    print(
        f"[labels] building FULL labels for {len(map_ids)} maps × {NUM_TX} TX ...",
        flush=True,
    )
    max_id = max(map_ids)
    scores = np.full((max_id + 1, NUM_TX), np.nan, dtype=np.float32)
    t0 = time.time()

    for i, m in enumerate(map_ids):
        buildings = load_gray(building_path(root, m))
        for t in range(NUM_TX):
            g = load_gray(gain_path(root, m, t))
            scores[m, t] = coverage_score(g, buildings)

        if (i + 1) % 20 == 0 or (i + 1) == len(map_ids):
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(map_ids) - i - 1) / max(rate, 1e-6)
            print(
                f"  [{i+1}/{len(map_ids)}] map={m} "
                f"best={int(np.nanargmax(scores[m]))} "
                f"score={float(np.nanmax(scores[m])):.2f}  ETA~{eta/60:.1f} min",
                flush=True,
            )

    np.save(scores_path, scores)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(map_ids)
    n = len(perm)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    splits = {
        "train": sorted(perm[:n_train].tolist()),
        "val": sorted(perm[n_train : n_train + n_val].tolist()),
        "test": sorted(perm[n_train + n_val :].tolist()),
    }
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)

    meta = {
        "thr": THR,
        "num_tx": NUM_TX,
        "gain_model": GAIN_MODEL,
        "n_maps": len(map_ids),
        "seed": SEED,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[labels] saved {scores_path}", flush=True)
    print(f"[labels] splits: {[ (k, len(v)) for k, v in splits.items() ]}", flush=True)
    if 0 in map_ids:
        print(
            f"[labels] map0 best TX={int(np.nanargmax(scores[0]))} "
            f"score={float(np.nanmax(scores[0])):.2f}",
            flush=True,
        )

    return scores, splits, map_ids


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CoveragePairDataset(Dataset):
    """Full production pairs: every (map, tx) in the split."""

    def __init__(self, root: Path, map_ids: list[int]):
        self.root = root
        self.samples = [(int(m), t) for m in map_ids for t in range(NUM_TX)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        map_id, tx_id = self.samples[idx]
        buildings = load_gray(building_path(self.root, map_id)) / 255.0
        gain = load_gray(gain_path(self.root, map_id, tx_id)) / 255.0
        txs = load_antennas(self.root, map_id)
        tx_ch = make_tx_channel(*buildings.shape, txs[tx_id])
        x = np.stack([buildings, tx_ch], axis=0)
        y = gain[None, ...]
        return torch.from_numpy(x), torch.from_numpy(y)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CoverageUNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.enc1 = DoubleConv(2, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out_conv = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out_conv(d1))


# ---------------------------------------------------------------------------
# Train / eval helpers
# ---------------------------------------------------------------------------
def continuous_score(coverage_img: np.ndarray, buildings_img: np.ndarray) -> float:
    free = buildings_img < 128
    if free.sum() == 0:
        return 0.0
    return float(100.0 * coverage_img[free].mean() / 255.0)


def free_space_l1(pred: torch.Tensor, target: torch.Tensor, buildings01: torch.Tensor) -> torch.Tensor:
    """L1 on free-space pixels only. buildings01 is x[:,0] in [0,1]."""
    free = (buildings01 < 0.5).float()
    # pred/target: B,1,H,W
    free = free.unsqueeze(1)
    denom = free.sum().clamp_min(1.0)
    return ((pred - target).abs() * free).sum() / denom


def coverage_pct_torch(img01: torch.Tensor, buildings01: torch.Tensor, thr01: float) -> torch.Tensor:
    """Per-batch coverage % (0-100) from maps in [0,1]. Returns (B,)."""
    free = buildings01 < 0.5
    good = (img01[:, 0] >= thr01) & free
    free_n = free.flatten(1).sum(1).clamp_min(1.0)
    good_n = good.flatten(1).sum(1).float()
    return 100.0 * good_n / free_n


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    buildings01: torch.Tensor,
    cov_loss_weight: float,
    thr: int = THR,
) -> tuple[torch.Tensor, dict]:
    thr01 = thr / 255.0
    l1 = free_space_l1(pred, target, buildings01)
    stats = {"l1": float(l1.detach().item())}
    if cov_loss_weight <= 0:
        return l1, stats
    pred_c = coverage_pct_torch(pred.float(), buildings01, thr01)
    tgt_c = coverage_pct_torch(target.float(), buildings01, thr01)
    # scale % difference into roughly similar magnitude as L1
    cov = F.l1_loss(pred_c / 100.0, tgt_c / 100.0)
    stats["cov"] = float(cov.detach().item())
    loss = l1 + cov_loss_weight * cov
    stats["loss"] = float(loss.detach().item())
    return loss, stats


def run_epoch(
    model,
    loader,
    device,
    optimizer,
    scaler,
    train_mode: bool,
    log_every: int,
    cov_loss_weight: float,
):
    model.train(train_mode)
    total, n = 0.0, 0
    for step, (x, y) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        buildings01 = x[:, 0]
        with torch.set_grad_enabled(train_mode):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(x)
                loss, stats = combined_loss(pred, y, buildings01, cov_loss_weight)
            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total += loss.item() * x.size(0)
        n += x.size(0)
        if train_mode and log_every > 0 and step % log_every == 0:
            extra = f" l1={stats['l1']:.4f}"
            if "cov" in stats:
                extra += f" cov={stats['cov']:.4f}"
            print(
                f"  step {step}/{len(loader)}  loss={loss.item():.4f}{extra}",
                flush=True,
            )
    return total / max(n, 1)


@torch.no_grad()
def predict_coverage(model, root: Path, map_id: int, tx_id: int, device) -> np.ndarray:
    model.eval()
    buildings = load_gray(building_path(root, map_id)) / 255.0
    txs = load_antennas(root, map_id)
    tx_ch = make_tx_channel(*buildings.shape, txs[tx_id])
    x = torch.from_numpy(np.stack([buildings, tx_ch], 0)[None, ...]).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        pred = model(x)
    return pred.float().cpu().numpy()[0, 0] * 255.0


@torch.no_grad()
def rank_map(model, root: Path, map_id: int, device, score_mode: str = "continuous"):
    buildings = load_gray(building_path(root, map_id))
    pred_scores = np.zeros(NUM_TX, dtype=np.float32)
    for t in range(NUM_TX):
        pred = predict_coverage(model, root, map_id, t, device)
        if score_mode == "hard":
            pred_scores[t] = coverage_score(pred, buildings)
        else:
            pred_scores[t] = continuous_score(pred, buildings)
    return pred_scores, np.argsort(-pred_scores)


@torch.no_grad()
def ranking_metrics_on_maps(
    model,
    root: Path,
    scores: np.ndarray,
    maps: list[int],
    device,
    score_mode: str = "continuous",
) -> dict:
    """Return mean GT rank / top5 hit / pct of oracle for UNet #1 picks."""
    ranks, pcts, top5 = [], [], 0
    for m in maps:
        gt = scores[m]
        _, order = rank_map(model, root, m, device, score_mode=score_mode)
        pick = int(order[0])
        oracle = int(np.nanargmax(gt))
        s = float(gt[pick])
        rank = 1 + int(np.sum(gt > s))
        pct = 100.0 * s / max(float(np.nanmax(gt)), 1e-6)
        ranks.append(rank)
        pcts.append(pct)
        if oracle in set(int(t) for t in order[:5]):
            top5 += 1
    n = max(len(maps), 1)
    return {
        "n_maps": len(maps),
        "mean_gt_rank": float(np.mean(ranks)) if ranks else 999.0,
        "mean_pct_opt": float(np.mean(pcts)) if pcts else 0.0,
        "top5_hit": 100.0 * top5 / n,
    }


def center_tx(root: Path, map_id: int) -> int:
    txs = load_antennas(root, map_id)
    return min(
        range(NUM_TX),
        key=lambda i: (txs[i][0] - 128) ** 2 + (txs[i][1] - 128) ** 2,
    )


def evaluate_test(
    model,
    root: Path,
    scores: np.ndarray,
    test_maps: list[int],
    device,
    out_path: Path,
    score_mode: str = "continuous",
):
    rows = []
    for i, m in enumerate(test_maps):
        gt = scores[m]
        _, order = rank_map(model, root, m, device, score_mode=score_mode)
        for method, tid in [
            ("oracle", int(np.nanargmax(gt))),
            ("unet", int(order[0])),
            ("center", center_tx(root, m)),
            ("random", int(np.random.default_rng(m).integers(0, NUM_TX))),
        ]:
            s = float(gt[tid])
            rows.append(
                {
                    "map": int(m),
                    "method": method,
                    "tx": int(tid),
                    "score": s,
                    "rank": 1 + int(np.sum(gt > s)),
                    "pct_opt": 100.0 * s / float(np.nanmax(gt)),
                }
            )
        print(
            f"  [{i+1}/{len(test_maps)}] map {m}: unet TX {int(order[0])}",
            flush=True,
        )

    print("\n[eval] summary on TEST maps:", flush=True)
    for method in ["oracle", "unet", "center", "random"]:
        sub = [r for r in rows if r["method"] == method]
        print(
            f"  {method:8s} mean_score={np.mean([r['score'] for r in sub]):5.2f} "
            f"mean_rank={np.mean([r['rank'] for r in sub]):5.1f} "
            f"mean_%opt={np.mean([r['pct_opt'] for r in sub]):5.1f}",
            flush=True,
        )

    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[eval] wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Full Coverage UNet training for HPC (ranking-aware v2)"
    )
    p.add_argument("--data-root", type=str, required=True, help="Path to RadioMapSeer root")
    p.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Where to save labels + checkpoints",
    )
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--base-ch", type=int, default=BASE_CH)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--log-every", type=int, default=LOG_EVERY)
    p.add_argument("--force-rebuild-labels", action="store_true")
    p.add_argument("--resume", type=str, default="", help="Optional checkpoint to resume")
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip post-train test ranking (slow)",
    )
    p.add_argument(
        "--eval-max-maps",
        type=int,
        default=-1,
        help="-1 = all test maps",
    )
    p.add_argument(
        "--cov-loss-weight",
        type=float,
        default=COV_LOSS_WEIGHT,
        help="Weight for coverage-%% auxiliary loss (0 disables)",
    )
    p.add_argument(
        "--rank-every",
        type=int,
        default=RANK_EVERY,
        help="Compute ranking metrics every N epochs (0=never during train)",
    )
    p.add_argument(
        "--rank-val-maps",
        type=int,
        default=RANK_VAL_MAPS,
        help="How many val maps to use for mid-train ranking (slow)",
    )
    p.add_argument(
        "--rank-score-mode",
        type=str,
        default="continuous",
        choices=["continuous", "hard"],
        help="Scoring used for ranking metrics / early-stop",
    )
    p.add_argument(
        "--stop-metric",
        type=str,
        default="rank_pct_opt",
        choices=["val_l1", "rank_pct_opt", "rank_top5"],
        help="Metric that controls saving best + early stop",
    )
    p.add_argument(
        "--no-cosine",
        action="store_true",
        help="Disable cosine LR schedule",
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60, flush=True)
    print("CoverageVLM Full UNet Training (HPC) — ranking-aware v2", flush=True)
    print(f"device      : {device}", flush=True)
    if device.type == "cuda":
        print(f"gpu         : {torch.cuda.get_device_name(0)}", flush=True)
    print(f"data_root   : {data_root}", flush=True)
    print(f"output_dir  : {out_dir}", flush=True)
    print(f"epochs      : {args.epochs}", flush=True)
    print(f"batch_size  : {args.batch_size}", flush=True)
    print(f"base_ch     : {args.base_ch}", flush=True)
    print(f"lr          : {args.lr}", flush=True)
    print(f"cov_loss_w  : {args.cov_loss_weight}", flush=True)
    print(f"stop_metric : {args.stop_metric}", flush=True)
    print(f"rank_every  : {args.rank_every}  maps={args.rank_val_maps}", flush=True)
    print(f"FULL DATA   : all maps × {NUM_TX} TX (no subset)", flush=True)
    print("=" * 60, flush=True)

    if not data_root.exists():
        raise FileNotFoundError(f"data-root not found: {data_root}")

    run_config = {
        "thr": THR,
        "num_tx": NUM_TX,
        "gain_model": GAIN_MODEL,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "base_ch": args.base_ch,
        "patience": args.patience,
        "cov_loss_weight": args.cov_loss_weight,
        "rank_every": args.rank_every,
        "rank_val_maps": args.rank_val_maps,
        "rank_score_mode": args.rank_score_mode,
        "stop_metric": args.stop_metric,
        "cosine_lr": not args.no_cosine,
        "data_root": str(data_root),
        "output_dir": str(out_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "full_dataset": True,
        "trainer_version": "v2_rank",
    }
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    scores, splits, map_ids = build_or_load_labels(
        data_root, labels_dir, force_rebuild=args.force_rebuild_labels
    )
    train_maps = splits["train"]
    val_maps = splits["val"]
    test_maps = splits["test"]
    print(
        f"[data] maps={len(map_ids)} train={len(train_maps)} "
        f"val={len(val_maps)} test={len(test_maps)}",
        flush=True,
    )

    train_ds = CoveragePairDataset(data_root, train_maps)
    val_ds = CoveragePairDataset(data_root, val_maps)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    print(
        f"[data] train_pairs={len(train_ds)} val_pairs={len(val_ds)} "
        f"steps/epoch≈{len(train_loader)}",
        flush=True,
    )

    model = CoverageUNet(base=args.base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] CoverageUNet params={n_params:.2f}M", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scheduler = None
    if not args.no_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
        )

    start_epoch = 1
    best_val = float("inf")
    best_rank_pct = -1.0
    best_rank_top5 = -1.0
    history = {
        "train": [],
        "val": [],
        "rank_mean_gt_rank": [],
        "rank_mean_pct_opt": [],
        "rank_top5_hit": [],
        "lr": [],
    }
    best_path = out_dir / "unet_best.pt"
    last_path = out_dir / "unet_last.pt"
    patience = 0

    # Fixed val subset for ranking (reproducible)
    rank_maps = list(val_maps[: max(1, args.rank_val_maps)])

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("val_l1", best_val))
        best_rank_pct = float(ckpt.get("rank_pct_opt", best_rank_pct))
        best_rank_top5 = float(ckpt.get("rank_top5", best_rank_top5))
        history = ckpt.get("history", history)
        print(
            f"[resume] from {args.resume} epoch={start_epoch-1} "
            f"best_val={best_val:.4f} best_pct_opt={best_rank_pct:.1f}",
            flush=True,
        )

    print(f"[train] starting epochs {start_epoch}..{args.epochs}", flush=True)
    print(f"[train] free-space L1 + cov_loss_weight={args.cov_loss_weight}", flush=True)
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            True,
            args.log_every,
            args.cov_loss_weight,
        )
        va = run_epoch(
            model,
            val_loader,
            device,
            optimizer,
            scaler,
            False,
            0,
            args.cov_loss_weight,
        )
        history["train"].append(tr)
        history["val"].append(va)
        cur_lr = optimizer.param_groups[0]["lr"]
        history["lr"].append(cur_lr)

        rank_stats = None
        do_rank = args.rank_every > 0 and (
            epoch == start_epoch
            or epoch % args.rank_every == 0
            or epoch == args.epochs
        )
        if do_rank:
            print(
                f"[rank] epoch {epoch}: scoring {len(rank_maps)} val maps "
                f"(mode={args.rank_score_mode}) ...",
                flush=True,
            )
            rank_stats = ranking_metrics_on_maps(
                model,
                data_root,
                scores,
                rank_maps,
                device,
                score_mode=args.rank_score_mode,
            )
            history["rank_mean_gt_rank"].append(rank_stats["mean_gt_rank"])
            history["rank_mean_pct_opt"].append(rank_stats["mean_pct_opt"])
            history["rank_top5_hit"].append(rank_stats["top5_hit"])
            print(
                f"[rank] mean_gt_rank={rank_stats['mean_gt_rank']:.1f}  "
                f"mean_%opt={rank_stats['mean_pct_opt']:.1f}  "
                f"top5_hit={rank_stats['top5_hit']:.1f}%",
                flush=True,
            )
        else:
            # keep series aligned with epochs for plotting (repeat last / nan)
            history["rank_mean_gt_rank"].append(
                history["rank_mean_gt_rank"][-1] if history["rank_mean_gt_rank"] else None
            )
            history["rank_mean_pct_opt"].append(
                history["rank_mean_pct_opt"][-1] if history["rank_mean_pct_opt"] else None
            )
            history["rank_top5_hit"].append(
                history["rank_top5_hit"][-1] if history["rank_top5_hit"] else None
            )

        # Decide if this epoch is "best"
        improved = False
        if args.stop_metric == "val_l1":
            if va < best_val - 1e-6:
                best_val = va
                improved = True
        elif args.stop_metric == "rank_top5":
            if rank_stats is None:
                # fall back to L1 if no rank this epoch
                if va < best_val - 1e-6:
                    best_val = va
                    improved = True
            elif rank_stats["top5_hit"] > best_rank_top5 + 1e-6:
                best_rank_top5 = rank_stats["top5_hit"]
                best_val = min(best_val, va)
                improved = True
        else:  # rank_pct_opt
            if rank_stats is None:
                if va < best_val - 1e-6:
                    best_val = va
                    improved = True
            elif rank_stats["mean_pct_opt"] > best_rank_pct + 1e-6:
                best_rank_pct = rank_stats["mean_pct_opt"]
                best_val = min(best_val, va)
                improved = True

        marker = ""
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_l1": va,
            "train_l1": tr,
            "rank_pct_opt": best_rank_pct,
            "rank_top5": best_rank_top5,
            "rank_stats": rank_stats,
            "history": history,
            "config": run_config,
        }
        torch.save(state, last_path)

        if improved:
            patience = 0
            torch.save(state, best_path)
            marker = "  <-- saved best"
        else:
            # Only count patience on epochs where we evaluated the stop metric
            if args.stop_metric == "val_l1" or rank_stats is not None:
                patience += 1

        print(
            f"epoch {epoch:02d}/{args.epochs}  train={tr:.4f}  val={va:.4f}  "
            f"lr={cur_lr:.2e}  patience={patience}{marker}",
            flush=True,
        )

        with open(out_dir / "history.json", "w") as f:
            json.dump(
                {
                    "train": history["train"],
                    "val": history["val"],
                    "rank_mean_gt_rank": history["rank_mean_gt_rank"],
                    "rank_mean_pct_opt": history["rank_mean_pct_opt"],
                    "rank_top5_hit": history["rank_top5_hit"],
                    "lr": history["lr"],
                    "best_val": best_val if best_val < float("inf") else None,
                    "best_rank_pct_opt": best_rank_pct if best_rank_pct >= 0 else None,
                    "best_rank_top5": best_rank_top5 if best_rank_top5 >= 0 else None,
                    "stop_metric": args.stop_metric,
                },
                f,
                indent=2,
            )

        if scheduler is not None:
            scheduler.step()

        if patience >= args.patience:
            print(
                f"[train] early stop at epoch {epoch} "
                f"(patience={args.patience}, metric={args.stop_metric})",
                flush=True,
            )
            break

    elapsed_min = (time.time() - t0) / 60.0
    print(
        f"[train] done in {elapsed_min:.1f} min | best val L1="
        f"{best_val if best_val < float('inf') else float('nan'):.4f} | "
        f"best_%opt={best_rank_pct:.1f} | best_top5={best_rank_top5:.1f}",
        flush=True,
    )
    print(f"[train] best checkpoint: {best_path}", flush=True)
    print(f"[train] last checkpoint: {last_path}", flush=True)

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(
            f"[eval] loaded best epoch={ckpt['epoch']} val_l1={ckpt['val_l1']:.4f}",
            flush=True,
        )

    if not args.skip_eval:
        maps = test_maps if args.eval_max_maps < 0 else test_maps[: args.eval_max_maps]
        print(
            f"[eval] ranking on {len(maps)} test maps "
            f"(80 UNet forwards each, mode={args.rank_score_mode}) ...",
            flush=True,
        )
        evaluate_test(
            model,
            data_root,
            scores,
            maps,
            device,
            out_dir / "eval_test_ranking.json",
            score_mode=args.rank_score_mode,
        )
        # Also print aggregate UNet-only summary via ranking_metrics
        summary = ranking_metrics_on_maps(
            model, data_root, scores, maps, device, score_mode=args.rank_score_mode
        )
        with open(out_dir / "eval_test_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[eval] summary: {summary}", flush=True)
    else:
        print("[eval] skipped (--skip-eval)", flush=True)

    print(
        "[done] copy this output-dir back locally to continue API/UI work.",
        flush=True,
    )


if __name__ == "__main__":
    main()

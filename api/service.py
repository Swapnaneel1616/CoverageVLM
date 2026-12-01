"""Model + ranking service used by the FastAPI app."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from rank_sites import load_model, rank_map_scored, score_pred
from train_unet_hpc import (
    NUM_TX,
    THR,
    building_path,
    center_tx,
    list_map_ids,
    load_antennas,
    load_gray,
    predict_coverage,
)

ROOT = Path(__file__).resolve().parents[1]


class CoverageService:
    def __init__(
        self,
        data_root: Path | None = None,
        checkpoint: Path | None = None,
        device: str = "auto",
        default_score_mode: str = "continuous",
        default_pred_thr: float = float(THR),
    ):
        self.data_root = (data_root or Path(os.getenv("DATA_ROOT", ROOT / "RadioMapSeer"))).resolve()
        self.checkpoint = (
            checkpoint
            or Path(os.getenv("CHECKPOINT", ROOT / "runs" / "full_unet_v1" / "unet_best.pt"))
        ).resolve()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.default_score_mode = default_score_mode
        self.default_pred_thr = default_pred_thr
        self.model = None
        self.model_meta: dict = {}

    def load(self) -> None:
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root not found: {self.data_root}")
        self.model = load_model(self.checkpoint, self.device)
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.model_meta = {
            "checkpoint": str(self.checkpoint),
            "epoch": ckpt.get("epoch"),
            "val_l1": ckpt.get("val_l1"),
            "base_ch": (ckpt.get("config") or {}).get("base_ch"),
            "device": str(self.device),
        }

    @property
    def ready(self) -> bool:
        return self.model is not None

    def maps(self) -> list[int]:
        return list_map_ids(self.data_root)

    def rank(
        self,
        map_id: int,
        top_k: int = 5,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> dict:
        self._ensure_ready()
        self._ensure_map(map_id)
        mode = score_mode or self.default_score_mode
        thr = self.default_pred_thr if pred_thr is None else pred_thr
        top_k = max(1, min(int(top_k), NUM_TX))

        pred_scores, order = rank_map_scored(
            self.model, self.data_root, map_id, self.device, mode, thr
        )
        txs = load_antennas(self.data_root, map_id)
        ranking = []
        for r, tid in enumerate(order[:top_k], start=1):
            tid = int(tid)
            x, y = txs[tid]
            ranking.append(
                {
                    "rank": r,
                    "tx_id": tid,
                    "score": float(pred_scores[tid]),
                    "x": int(x),
                    "y": int(y),
                }
            )
        best = ranking[0]
        return {
            "map_id": map_id,
            "score_mode": mode,
            "pred_thr": thr if mode == "hard" else None,
            "num_tx": NUM_TX,
            "top_k": top_k,
            "best_tx_id": best["tx_id"],
            "ranking": ranking,
        }

    def coverage(
        self,
        map_id: int,
        tx_id: int,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> dict:
        self._ensure_ready()
        self._ensure_map(map_id)
        if tx_id < 0 or tx_id >= NUM_TX:
            raise ValueError(f"tx_id must be in 0..{NUM_TX - 1}")
        mode = score_mode or self.default_score_mode
        thr = self.default_pred_thr if pred_thr is None else pred_thr

        buildings = load_gray(building_path(self.data_root, map_id))
        txs = load_antennas(self.data_root, map_id)
        pred = predict_coverage(self.model, self.data_root, map_id, tx_id, self.device)
        score = float(score_pred(pred, buildings, mode, thr))
        x, y = txs[tx_id]
        return {
            "map_id": map_id,
            "tx_id": tx_id,
            "x": int(x),
            "y": int(y),
            "score": score,
            "score_mode": mode,
            "coverage": pred.astype(np.float32),
            "buildings": buildings.astype(np.float32),
        }

    def coverage_png_bytes(
        self,
        map_id: int,
        tx_id: int,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> tuple[bytes, dict]:
        result = self.coverage(map_id, tx_id, score_mode, pred_thr)
        # Overlay: grayscale predicted gain; mark TX in red channel via RGB
        cov = np.clip(result["coverage"], 0, 255).astype(np.uint8)
        bld = result["buildings"]
        rgb = np.stack([cov, cov, cov], axis=-1)
        # darken buildings slightly for context
        building_mask = bld >= 128
        rgb[building_mask] = (rgb[building_mask] * 0.35).astype(np.uint8)
        y, x = result["y"], result["x"]
        self._draw_marker(rgb, x, y, (255, 40, 40), size=3)
        img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        meta = {
            "map_id": result["map_id"],
            "tx_id": result["tx_id"],
            "x": result["x"],
            "y": result["y"],
            "score": result["score"],
            "score_mode": result["score_mode"],
        }
        return buf.getvalue(), meta

    def buildings_png_bytes(
        self,
        map_id: int,
        markers: list[dict] | None = None,
    ) -> bytes:
        """City building map with optional numbered boxes [{x,y,label}]."""
        self._ensure_map(map_id)
        bld = load_gray(building_path(self.data_root, map_id))
        # Light background, dark buildings
        base = np.full(bld.shape, 235, dtype=np.uint8)
        base[bld >= 128] = 40
        rgb = np.stack([base, base, base], axis=-1)
        img = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        for m in markers or []:
            self._draw_numbered_box(
                draw, int(m["x"]), int(m["y"]), str(m.get("label", "?")), font
            )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def plan(
        self,
        map_id: int,
        top_k: int = 3,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> dict:
        """User-facing plan: ranked sites + center/random baselines + optional GT."""
        self._ensure_ready()
        self._ensure_map(map_id)
        mode = score_mode or self.default_score_mode
        thr = self.default_pred_thr if pred_thr is None else pred_thr
        top_k = max(1, min(int(top_k), NUM_TX))

        pred_scores, order = rank_map_scored(
            self.model, self.data_root, map_id, self.device, mode, thr
        )
        txs = load_antennas(self.data_root, map_id)

        sites = []
        ranking = []
        for i, tid in enumerate(order[:top_k]):
            tid = int(tid)
            row = {
                "rank": i + 1,
                "tx_id": tid,
                "score": float(pred_scores[tid]),
                "x": int(txs[tid][0]),
                "y": int(txs[tid][1]),
            }
            ranking.append(row)
            sites.append({**row, "site_label": f"Site #{i + 1}"})

        c_tx = int(center_tx(self.data_root, map_id))
        r_tx = int(np.random.default_rng(map_id).integers(0, NUM_TX))

        def _site(name: str, tid: int) -> dict:
            return {
                "name": name,
                "tx_id": tid,
                "score": float(pred_scores[tid]),
                "x": int(txs[tid][0]),
                "y": int(txs[tid][1]),
            }

        baselines = {
            "recommended": _site("Recommended (AI)", int(order[0])),
            "map_center": _site("Map center guess", c_tx),
            "random": _site("Random guess", r_tx),
        }
        best_base = max(baselines.values(), key=lambda s: s["score"])["score"]
        for s in baselines.values():
            s["vs_best_pct"] = (
                100.0 * s["score"] / best_base if best_base > 1e-6 else 0.0
            )

        gt_info = None
        labels_path = ROOT / "runs" / "full_unet_v1" / "labels" / "scores.npy"
        if labels_path.exists():
            gt_all = np.load(labels_path)
            if 0 <= map_id < gt_all.shape[0]:
                gt = gt_all[map_id]
                oracle = int(np.nanargmax(gt))
                rec = int(order[0])
                gt_info = {
                    "oracle_tx_id": oracle,
                    "oracle_gt_pct": float(gt[oracle]),
                    "recommended_gt_pct": float(gt[rec]),
                    "pct_of_oracle": float(
                        100.0 * gt[rec] / max(float(gt[oracle]), 1e-6)
                    ),
                }

        return {
            "map_id": map_id,
            "score_mode": mode,
            "pred_thr": thr if mode == "hard" else None,
            "num_tx": NUM_TX,
            "top_k": top_k,
            "best_tx_id": int(order[0]),
            "ranking": ranking,
            "sites": sites,
            "baselines": baselines,
            "gt": gt_info,
            "headline": (
                f"Best place to start: {sites[0]['site_label']} "
                f"near ({sites[0]['x']}, {sites[0]['y']})"
            ),
        }

    @staticmethod
    def _draw_marker(rgb: np.ndarray, x: int, y: int, color: tuple, size: int = 3) -> None:
        h, w = rgb.shape[:2]
        for dy in range(-size, size + 1):
            for dx in range(-size, size + 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    rgb[yy, xx] = color

    @staticmethod
    def _draw_numbered_box(draw: ImageDraw.ImageDraw, x: int, y: int, label: str, font) -> None:
        box = 18
        x0, y0 = x - box // 2, y - box // 2
        x1, y1 = x0 + box, y0 + box
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        # Center-ish digit
        tw = draw.textlength(label, font=font) if hasattr(draw, "textlength") else 8
        draw.text((x - tw / 2, y - 7), label, fill=(0, 0, 0), font=font)

    def training_metrics(self) -> dict:
        """Load HPC training history/config for the UI metrics panel."""
        run_dir = ROOT / "runs" / "full_unet_v1"
        history_path = run_dir / "history.json"
        config_path = run_dir / "run_config.json"
        if not history_path.exists():
            raise FileNotFoundError(f"No training history at {history_path}")
        with open(history_path, encoding="utf-8") as f:
            history = json.load(f)
        config = {}
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        train = history.get("train") or []
        val = history.get("val") or []
        best_val = history.get("best_val")
        best_epoch = None
        if val and best_val is not None:
            try:
                best_epoch = 1 + int(np.argmin(np.abs(np.asarray(val) - best_val)))
            except Exception:
                best_epoch = 1 + int(np.argmin(val))
        return {
            "run_dir": str(run_dir),
            "best_val_l1": best_val,
            "best_epoch": best_epoch,
            "epochs_ran": len(train),
            "train_l1": train,
            "val_l1": val,
            "config": config,
            "note": (
                "Coverage UNet is a regression model (predicts gain maps). "
                "Primary metric is L1 pixel error, not classification FP/FN. "
                "Lower L1 is better."
            ),
        }

    def _ensure_ready(self) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded")

    def _ensure_map(self, map_id: int) -> None:
        path = building_path(self.data_root, map_id)
        if not path.exists():
            raise FileNotFoundError(f"Map {map_id} not found at {path}")


# Process-wide singleton for the API
service = CoverageService()

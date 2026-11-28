"""Model + ranking service used by the FastAPI app."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rank_sites import load_model, rank_map_scored, score_pred
from train_unet_hpc import (
    NUM_TX,
    THR,
    building_path,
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
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                yy, xx = y + dy, x + dx
                if 0 <= yy < rgb.shape[0] and 0 <= xx < rgb.shape[1]:
                    rgb[yy, xx] = (255, 40, 40)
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

    def _ensure_ready(self) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded")

    def _ensure_map(self, map_id: int) -> None:
        path = building_path(self.data_root, map_id)
        if not path.exists():
            raise FileNotFoundError(f"Map {map_id} not found at {path}")


# Process-wide singleton for the API
service = CoverageService()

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

# Prefer newest ranking-aware run for demos; fall back if missing.
_CHECKPOINT_CANDIDATES = (
    ROOT / "runs" / "full_unet_v3_top5" / "unet_best.pt",
    ROOT / "runs" / "full_unet_v2_rank" / "unet_best.pt",
    ROOT / "runs" / "full_unet_v1" / "unet_best.pt",
)


def _resolve_checkpoint(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env = os.getenv("CHECKPOINT")
    if env:
        return Path(env).resolve()
    for path in _CHECKPOINT_CANDIDATES:
        if path.exists():
            return path.resolve()
    return _CHECKPOINT_CANDIDATES[0].resolve()


def _labels_scores_path(checkpoint: Path) -> Path:
    """Prefer labels next to the active checkpoint, then older runs."""
    siblings = [
        checkpoint.parent / "labels" / "scores.npy",
        ROOT / "runs" / "full_unet_v3_top5" / "labels" / "scores.npy",
        ROOT / "runs" / "full_unet_v2_rank" / "labels" / "scores.npy",
        ROOT / "runs" / "full_unet_v1" / "labels" / "scores.npy",
        ROOT / "labels" / "scores.npy",
    ]
    for path in siblings:
        if path.exists():
            return path
    return siblings[0]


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
        self.checkpoint = _resolve_checkpoint(checkpoint)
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

    def _all_tx_predictions(
        self,
        map_id: int,
        score_mode: str,
        pred_thr: float,
    ) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
        """Predict coverage for all 80 TX. Returns buildings, txs, preds[N,H,W], scores[N]."""
        buildings = load_gray(building_path(self.data_root, map_id))
        txs = load_antennas(self.data_root, map_id)
        preds = np.zeros((NUM_TX, *buildings.shape), dtype=np.float32)
        scores = np.zeros(NUM_TX, dtype=np.float32)
        for t in range(NUM_TX):
            pred = predict_coverage(self.model, self.data_root, map_id, t, self.device)
            preds[t] = pred
            scores[t] = score_pred(pred, buildings, score_mode, pred_thr)
        return buildings, txs, preds, scores

    @staticmethod
    def _free_coverage_pct(
        combined: np.ndarray, buildings: np.ndarray, thr: float
    ) -> float:
        free = buildings < 128
        n_free = int(free.sum())
        if n_free == 0:
            return 0.0
        good = (combined >= thr) & free
        return float(100.0 * good.sum() / n_free)

    def _greedy_multi_tower(
        self,
        preds: np.ndarray,
        scores: np.ndarray,
        txs: list,
        buildings: np.ndarray,
        max_towers: int,
        coverage_target: float,
        thr: float,
        min_dist: float = 24.0,
    ) -> tuple[list[int], list[float]]:
        """
        Greedy place towers to cover free space. Stops at target or max_towers.
        Returns (selected_tx_ids, coverage_pct_after_each).
        """
        free = buildings < 128
        combined = np.zeros(buildings.shape, dtype=np.float32)
        selected: list[int] = []
        curve: list[float] = []
        remaining = set(range(NUM_TX))

        for _ in range(max_towers):
            pct = self._free_coverage_pct(combined, buildings, thr)
            if pct >= coverage_target and selected:
                break

            best_tid = None
            best_gain = -1.0
            for tid in remaining:
                if selected:
                    x, y = txs[tid]
                    too_close = False
                    for sid in selected:
                        sx, sy = txs[sid]
                        if (x - sx) ** 2 + (y - sy) ** 2 < min_dist**2:
                            too_close = True
                            break
                    if too_close:
                        continue

                cand = np.maximum(combined, preds[tid])
                new_pct = self._free_coverage_pct(cand, buildings, thr)
                # Prefer sites that add newly covered free pixels; break ties by score
                gain = new_pct - pct
                tie = 0.001 * float(scores[tid])
                if gain + tie > best_gain:
                    best_gain = gain + tie
                    best_tid = tid

            # If distance filter blocked everyone, fall back to best score among remaining
            if best_tid is None:
                best_tid = max(remaining, key=lambda t: float(scores[t]))
                cand = np.maximum(combined, preds[best_tid])
                best_gain = self._free_coverage_pct(cand, buildings, thr) - pct

            # Stop if another tower barely helps and we already have ≥1
            if selected and best_gain < 0.5:
                break

            selected.append(int(best_tid))
            remaining.remove(best_tid)
            combined = np.maximum(combined, preds[best_tid])
            curve.append(self._free_coverage_pct(combined, buildings, thr))

            if curve[-1] >= coverage_target:
                break

        return selected, curve

    def coverage_png_bytes(
        self,
        map_id: int,
        tx_id: int | None = None,
        tx_ids: list[int] | None = None,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> tuple[bytes, dict]:
        self._ensure_ready()
        self._ensure_map(map_id)
        mode = score_mode or self.default_score_mode
        thr = self.default_pred_thr if pred_thr is None else pred_thr

        ids = list(tx_ids or [])
        if tx_id is not None and tx_id not in ids:
            ids = [int(tx_id), *ids]
        if not ids:
            raise ValueError("Provide tx_id or tx_ids")
        for tid in ids:
            if tid < 0 or tid >= NUM_TX:
                raise ValueError(f"tx_id must be in 0..{NUM_TX - 1}")

        buildings = load_gray(building_path(self.data_root, map_id))
        txs = load_antennas(self.data_root, map_id)
        combined = None
        for tid in ids:
            pred = predict_coverage(self.model, self.data_root, map_id, tid, self.device)
            combined = pred if combined is None else np.maximum(combined, pred)
        assert combined is not None

        cov_pct = self._free_coverage_pct(combined, buildings, thr)
        cov = np.clip(combined, 0, 255).astype(np.uint8)
        rgb = np.stack([cov, cov, cov], axis=-1)
        building_mask = buildings >= 128
        rgb[building_mask] = (rgb[building_mask] * 0.35).astype(np.uint8)
        for tid in ids:
            x, y = int(txs[tid][0]), int(txs[tid][1])
            self._draw_marker(rgb, x, y, (255, 40, 40), size=3)
        img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        meta = {
            "map_id": map_id,
            "tx_id": ids[0],
            "tx_ids": ids,
            "x": int(txs[ids[0]][0]),
            "y": int(txs[ids[0]][1]),
            "score": cov_pct,
            "coverage_pct": cov_pct,
            "score_mode": mode,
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
        top_k: int = 5,
        max_towers: int = 1,
        coverage_target: float = 70.0,
        score_mode: str | None = None,
        pred_thr: float | None = None,
    ) -> dict:
        """
        User-facing plan.

        max_towers=1 → single-site mode: top_k alternatives for one tower.
        max_towers>1 → greedy multi-tower: place until coverage_target % free
        space is covered (signal ≥ thr) or budget is hit; return recommended
        set + unused alternatives.
        """
        self._ensure_ready()
        self._ensure_map(map_id)
        mode = score_mode or self.default_score_mode
        thr = self.default_pred_thr if pred_thr is None else pred_thr
        top_k = max(1, min(int(top_k), NUM_TX))
        max_towers = max(1, min(int(max_towers), NUM_TX))
        coverage_target = float(np.clip(coverage_target, 1.0, 100.0))

        buildings, txs, preds, pred_scores = self._all_tx_predictions(
            map_id, mode, thr
        )
        order = np.argsort(-pred_scores)

        c_tx = int(center_tx(self.data_root, map_id))
        r_tx = int(np.random.default_rng(map_id).integers(0, NUM_TX))

        def _row(tid: int, rank: int) -> dict:
            tid = int(tid)
            return {
                "rank": rank,
                "tx_id": tid,
                "score": float(pred_scores[tid]),
                "x": int(txs[tid][0]),
                "y": int(txs[tid][1]),
            }

        def _baseline(name: str, tid: int) -> dict:
            return {
                "name": name,
                "tx_id": int(tid),
                "score": float(pred_scores[tid]),
                "x": int(txs[tid][0]),
                "y": int(txs[tid][1]),
            }

        plan_mode = "single" if max_towers == 1 else "multi"
        coverage_curve: list[float] = []
        alternatives: list[dict] = []
        # Soft UNet maps rarely exceed thr=100 on most free pixels; for "map covered"
        # planning use a gentler gate in continuous mode so early-stop can fire.
        cover_thr = float(thr) if mode == "hard" else float(min(thr, 70.0))

        if plan_mode == "single":
            selected_ids = [int(order[0])]
            ranking = [_row(tid, i + 1) for i, tid in enumerate(order[:top_k])]
            sites = [{**r, "site_label": f"Site #{r['rank']}"} for r in ranking]
            coverage_pct = self._free_coverage_pct(
                preds[selected_ids[0]], buildings, cover_thr
            )
            coverage_curve = [coverage_pct]
            headline = (
                f"Best place for 1 tower: {sites[0]['site_label']} "
                f"near ({sites[0]['x']}, {sites[0]['y']})"
            )
            # In single mode, sites ARE the alternatives list (top-k)
            alternatives = sites[1:]
        else:
            selected_ids, coverage_curve = self._greedy_multi_tower(
                preds=preds,
                scores=pred_scores,
                txs=txs,
                buildings=buildings,
                max_towers=max_towers,
                coverage_target=coverage_target,
                thr=cover_thr,
            )
            coverage_pct = coverage_curve[-1] if coverage_curve else 0.0
            ranking = [_row(tid, i + 1) for i, tid in enumerate(selected_ids)]
            sites = [
                {
                    **r,
                    "site_label": f"Tower #{r['rank']}",
                    "coverage_after_pct": float(coverage_curve[i])
                    if i < len(coverage_curve)
                    else coverage_pct,
                }
                for i, r in enumerate(ranking)
            ]
            selected_set = set(selected_ids)
            alt_ids = [int(t) for t in order if int(t) not in selected_set][:top_k]
            alternatives = [
                {**_row(tid, i + 1), "site_label": f"Alt #{i + 1}"}
                for i, tid in enumerate(alt_ids)
            ]
            n = len(selected_ids)
            stopped = (
                "coverage target"
                if coverage_pct >= coverage_target
                else ("budget" if n >= max_towers else "diminishing returns")
            )
            headline = (
                f"Recommended {n} tower{'s' if n != 1 else ''} "
                f"(max {max_towers}) — ~{coverage_pct:.0f}% free-space coverage "
                f"(stopped: {stopped})"
            )

        baselines = {
            "recommended": _baseline("Recommended (AI)", selected_ids[0]),
            "map_center": _baseline("Map center guess", c_tx),
            "random": _baseline("Random guess", r_tx),
        }
        best_base = max(baselines.values(), key=lambda s: s["score"])["score"]
        for s in baselines.values():
            s["vs_best_pct"] = (
                100.0 * s["score"] / best_base if best_base > 1e-6 else 0.0
            )

        gt_info = None
        labels_path = _labels_scores_path(self.checkpoint)
        if labels_path.exists():
            gt_all = np.load(labels_path)
            if 0 <= map_id < gt_all.shape[0]:
                gt = gt_all[map_id]
                oracle = int(np.nanargmax(gt))
                rec = int(selected_ids[0])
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
            "plan_mode": plan_mode,
            "score_mode": mode,
            "pred_thr": thr,
            "cover_thr": cover_thr,
            "num_tx": NUM_TX,
            "top_k": top_k,
            "max_towers": max_towers,
            "coverage_target": coverage_target,
            "coverage_pct": float(coverage_pct),
            "coverage_curve": [float(x) for x in coverage_curve],
            "towers_used": len(selected_ids),
            "best_tx_id": int(selected_ids[0]),
            "selected_tx_ids": [int(t) for t in selected_ids],
            "ranking": ranking,
            "sites": sites,
            "alternatives": alternatives,
            "baselines": baselines,
            "gt": gt_info,
            "headline": headline,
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
        env_run = os.getenv("RUN_DIR")
        run_dir = Path(env_run).resolve() if env_run else self.checkpoint.parent
        history_path = run_dir / "history.json"
        config_path = run_dir / "run_config.json"
        eval_path = run_dir / "eval_test_summary.json"
        if not history_path.exists():
            raise FileNotFoundError(f"No training history at {history_path}")
        with open(history_path, encoding="utf-8") as f:
            history = json.load(f)
        config = {}
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        test_summary = {}
        if eval_path.exists():
            with open(eval_path, encoding="utf-8") as f:
                test_summary = json.load(f)
        train = history.get("train") or []
        val = history.get("val") or []
        best_val = history.get("best_val")
        best_epoch = None
        if val and best_val is not None:
            try:
                best_epoch = 1 + int(np.argmin(np.abs(np.asarray(val) - best_val)))
            except Exception:
                best_epoch = 1 + int(np.argmin(val))
        stop_metric = history.get("stop_metric") or config.get("stop_metric")
        return {
            "run_dir": str(run_dir),
            "checkpoint": str(self.checkpoint),
            "best_val_l1": best_val,
            "best_epoch": best_epoch,
            "epochs_ran": len(train),
            "train_l1": train,
            "val_l1": val,
            "rank_top5_hit": history.get("rank_top5_hit") or [],
            "rank_mean_pct_opt": history.get("rank_mean_pct_opt") or [],
            "best_rank_top5": history.get("best_rank_top5"),
            "best_rank_pct_opt": history.get("best_rank_pct_opt"),
            "stop_metric": stop_metric,
            "test_summary": test_summary,
            "config": config,
            "note": (
                "Coverage UNet predicts radio gain maps, then ranks 80 TX sites. "
                "Demo checkpoint is ranking-aware (v3). Test metrics: mean % of "
                "oracle coverage and top-5 hit rate on held-out maps. Lower L1 is "
                "better for reconstruction; higher %opt / top-5 is better for placement."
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

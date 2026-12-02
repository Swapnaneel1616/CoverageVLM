"""
CoverageVLM FastAPI (Steps 2 + 4).

Run from project root:
  uvicorn api.main:app --reload --port 8000

Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from api.explain import chat_about_result, explain_coverage, explain_ready
from api.service import service


class RankRequest(BaseModel):
    map_id: int = Field(..., ge=0, description="RadioMapSeer map id")
    top_k: int = Field(5, ge=1, le=80)
    score_mode: Literal["hard", "continuous"] = "continuous"
    pred_thr: float = Field(100.0, ge=0, le=255)


class RankItem(BaseModel):
    rank: int
    tx_id: int
    score: float
    x: int
    y: int


class RankResponse(BaseModel):
    map_id: int
    score_mode: str
    pred_thr: float | None
    num_tx: int
    top_k: int
    best_tx_id: int
    ranking: list[RankItem]


class ExplainRequest(BaseModel):
    map_id: int = Field(..., ge=0)
    tx_id: int = Field(..., ge=0, le=79)
    score_mode: Literal["hard", "continuous"] = "continuous"
    pred_thr: float = Field(100.0, ge=0, le=255)
    # auto → luna; strong/follow_up → terra
    mode: Literal["auto", "default", "strong", "follow_up"] = "auto"
    prompt: str | None = Field(
        None,
        description="Optional user question / refine instruction",
    )
    ranking: list[dict[str, Any]] | None = Field(
        None,
        description="Optional top-k ranking rows from /rank for context",
    )
    use_cache: bool = True


class PlanRequest(BaseModel):
    map_id: int = Field(..., ge=0)
    top_k: int = Field(5, ge=1, le=10, description="Alternatives to show (single) or unused alts (multi)")
    max_towers: int = Field(
        1,
        ge=1,
        le=20,
        description="Tower budget. 1 = single-site top-k; >1 = greedy multi until covered or budget",
    )
    coverage_target: float = Field(
        70.0,
        ge=1.0,
        le=100.0,
        description="Stop early when this %% of free space is covered (multi mode)",
    )
    score_mode: Literal["hard", "continuous"] = "continuous"
    pred_thr: float = Field(100.0, ge=0, le=255)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    plan: dict[str, Any]
    selected_tx_id: int | None = None
    selected_site_label: str | None = None
    include_coverage_image: bool = True
    history: list[dict[str, Any]] | None = None
    mode: Literal["auto", "default", "strong", "follow_up"] = "auto"
    score_mode: Literal["hard", "continuous"] = "continuous"
    pred_thr: float = Field(100.0, ge=0, le=255)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[api] loading Coverage UNet ...")
    try:
        service.load()
        print("[api] ready", service.model_meta)
    except Exception as e:
        # Keep server up so /health can report the error
        print(f"[api] FAILED to load model: {e}")
        service.model = None
        service.model_meta = {"error": str(e)}
    yield


app = FastAPI(
    title="CoverageVLM API",
    description=(
        "Rank urban TX sites with Coverage UNet; explain with VLM "
        "(gpt-6-luna / gpt-6.1-terra routing)."
    ),
    version="0.6.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok" if service.ready else "model_not_loaded",
        "ready": service.ready,
        "data_root": str(service.data_root),
        "checkpoint": str(service.checkpoint),
        "model": service.model_meta,
        "explain": explain_ready(),
    }


@app.get("/maps")
def maps():
    if not service.data_root.exists():
        raise HTTPException(500, f"Data root missing: {service.data_root}")
    ids = service.maps()
    return {"count": len(ids), "map_ids": ids}


@app.post("/rank", response_model=RankResponse)
def rank(body: RankRequest):
    if not service.ready:
        raise HTTPException(503, "Model not loaded — check /health")
    try:
        result = service.rank(
            map_id=body.map_id,
            top_k=body.top_k,
            score_mode=body.score_mode,
            pred_thr=body.pred_thr,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    return result


@app.post("/plan")
def plan(body: PlanRequest):
    """Tower plan: single top-k or multi-tower greedy (budget + early stop)."""
    if not service.ready:
        raise HTTPException(503, "Model not loaded — check /health")
    try:
        return service.plan(
            map_id=body.map_id,
            top_k=body.top_k,
            max_towers=body.max_towers,
            coverage_target=body.coverage_target,
            score_mode=body.score_mode,
            pred_thr=body.pred_thr,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/maps/{map_id}/buildings")
def buildings(
    map_id: int,
    mark_x: list[int] | None = Query(None),
    mark_y: list[int] | None = Query(None),
    mark_label: list[str] | None = Query(None),
):
    """City building preview PNG with optional numbered boxes."""
    try:
        markers = []
        xs = mark_x or []
        ys = mark_y or []
        labels = mark_label or []
        for i, (x, y) in enumerate(zip(xs, ys)):
            label = labels[i] if i < len(labels) else str(i + 1)
            markers.append({"x": x, "y": y, "label": label})
        png = service.buildings_png_bytes(map_id, markers=markers or None)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    return Response(content=png, media_type="image/png")


@app.get("/metrics/training")
def training_metrics():
    """HPC training curves + config for the metrics panel."""
    try:
        return service.training_metrics()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/coverage")
def coverage(
    map_id: int = Query(..., ge=0),
    tx_id: int | None = Query(None, ge=0, le=79),
    tx_ids: list[int] | None = Query(None, description="Repeat for multi-tower combined coverage"),
    score_mode: Literal["hard", "continuous"] = "continuous",
    pred_thr: float = Query(100.0, ge=0, le=255),
):
    """Return predicted coverage overlay PNG (single or combined max over towers)."""
    if not service.ready:
        raise HTTPException(503, "Model not loaded — check /health")
    try:
        png, meta = service.coverage_png_bytes(
            map_id=map_id,
            tx_id=tx_id,
            tx_ids=tx_ids,
            score_mode=score_mode,
            pred_thr=pred_thr,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e

    headers = {
        "X-Map-Id": str(meta["map_id"]),
        "X-Tx-Id": str(meta["tx_id"]),
        "X-Tx-Ids": ",".join(str(t) for t in meta.get("tx_ids") or [meta["tx_id"]]),
        "X-Score": f"{meta['score']:.4f}",
        "X-Score-Mode": str(meta["score_mode"]),
    }
    return Response(content=png, media_type="image/png", headers=headers)


@app.post("/explain")
def explain(body: ExplainRequest):
    """VLM explanation of dead zones / why this TX (Luna default, Terra if strong)."""
    if not service.ready:
        raise HTTPException(503, "Model not loaded — check /health")
    try:
        png, meta = service.coverage_png_bytes(
            map_id=body.map_id,
            tx_id=body.tx_id,
            score_mode=body.score_mode,
            pred_thr=body.pred_thr,
        )
        result = explain_coverage(
            map_id=body.map_id,
            tx_id=body.tx_id,
            score=float(meta["score"]),
            score_mode=str(meta["score_mode"]),
            x=int(meta["x"]),
            y=int(meta["y"]),
            ranking=body.ranking,
            png_bytes=png,
            user_prompt=body.prompt,
            mode=body.mode,
            use_cache=body.use_cache,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    return result


@app.post("/chat")
def chat(body: ChatRequest):
    """Scoped VLM chat locked to the current prediction result."""
    if not service.ready:
        raise HTTPException(503, "Model not loaded — check /health")
    try:
        plan = dict(body.plan)
        plan["selected_tx_id"] = body.selected_tx_id
        plan["selected_site_label"] = body.selected_site_label
        png = None
        if body.include_coverage_image and body.selected_tx_id is not None:
            png, _meta = service.coverage_png_bytes(
                map_id=int(plan["map_id"]),
                tx_id=int(body.selected_tx_id),
                score_mode=body.score_mode,
                pred_thr=body.pred_thr,
            )
        return chat_about_result(
            message=body.message,
            plan_context=plan,
            png_bytes=png,
            history=body.history,
            mode=body.mode,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e

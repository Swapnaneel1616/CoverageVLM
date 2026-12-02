"""
Step 4 — VLM explain with cost-aware model routing + cache.

Default:  gpt-6-luna   (cheap, high-volume)
Strong:   gpt-6.1-terra (visual reasoning)

Env:
  OPENAI_API_KEY
  OPENAI_MODEL_DEFAULT=gpt-6-luna
  OPENAI_MODEL_VISION=gpt-6.1-terra
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_MODEL = os.getenv("OPENAI_MODEL_DEFAULT", "gpt-6-luna")
VISION_MODEL = os.getenv("OPENAI_MODEL_VISION", "gpt-6.1-terra")
CACHE_DIR = Path(os.getenv("EXPLAIN_CACHE_DIR", ROOT / ".cache" / "explain"))


SYSTEM_PROMPT = """You are CoverageVLM, a visual copilot for urban transmitter placement.
You explain radio coverage on city building maps. Be concrete and concise.
Dark solid blocks are buildings (obstacles). Brighter free-space = stronger predicted signal.
The red mark is the selected transmitter location.
Do NOT invent precise dB values. Use the provided scores and what you see in the image.
Respond in JSON only with keys:
  summary (string, 1-2 sentences),
  dead_zones (array of short strings),
  why_this_site (array of short strings),
  refine_suggestion (string: optional next action or empty).
"""

CHAT_SYSTEM_PROMPT = """You are CoverageVLM Chat — a tower-placement assistant.

HARD SCOPE RULES (must follow):
1. You may ONLY discuss the CURRENT prediction result provided in context:
   this map id, ranked sites (#1,#2,…), scores, coordinates, coverage image, baselines, GT notes.
2. If the user asks about anything else (other cities, coding, politics, general trivia,
   unrelated radio theory, other products), refuse briefly and redirect them to ask about
   THIS map's coverage / site choice / dead zones / refine ideas.
3. Do NOT invent transmitter IDs, scores, or coordinates that are not in the context.
4. Be fully explainable: say WHAT you see, WHY it matters for placement, and HOW it relates
   to the ranked sites. Prefer short clear paragraphs or bullets.
5. Dark blocks = buildings. Bright free space = stronger predicted signal. Numbered boxes = ranked sites.

Respond as plain helpful chat text (not JSON). Do NOT use Markdown emphasis (no **bold** or *italics*).
Keep answers under ~180 words unless the user asks for more detail.
"""


def _strip_md_noise(text: str) -> str:
    """Remove common Markdown bold/italic markers so the UI shows clean plain text."""
    import re

    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    return text.replace("**", "")


def _cache_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_cache(key: str) -> dict | None:
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_cache(key: str, value: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{key}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


def route_model(mode: str) -> str:
    """mode: auto|default|strong  (follow-ups / detailed → strong)."""
    m = (mode or "auto").lower()
    if m in {"strong", "vision", "terra", "followup", "follow_up"}:
        return VISION_MODEL
    return DEFAULT_MODEL


def explain_ready() -> dict:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return {
        "openai_key_set": bool(key),
        "default_model": DEFAULT_MODEL,
        "vision_model": VISION_MODEL,
        "cache_dir": str(CACHE_DIR),
    }


def explain_coverage(
    *,
    map_id: int,
    tx_id: int,
    score: float,
    score_mode: str,
    x: int,
    y: int,
    ranking: list[dict] | None,
    png_bytes: bytes,
    user_prompt: str | None = None,
    mode: str = "auto",
    use_cache: bool = True,
) -> dict:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not set. Add it to .env in the project root."
        )

    model = route_model(mode)
    prompt = (user_prompt or "").strip() or (
        "Explain dead zones and why this transmitter site was recommended. "
        "Suggest one refine idea if coverage looks uneven."
    )

    rank_lines = []
    for r in (ranking or [])[:5]:
        rank_lines.append(
            f"  rank {r.get('rank')}: TX {r.get('tx_id')} "
            f"score={float(r.get('score', 0)):.2f}% at ({r.get('x')},{r.get('y')})"
        )
    rank_block = "\n".join(rank_lines) if rank_lines else "  (not provided)"

    text = (
        f"Map id: {map_id}\n"
        f"Selected TX: {tx_id} at pixel ({x}, {y})\n"
        f"Predicted score: {score:.2f}% (score_mode={score_mode})\n"
        f"Top ranked candidates:\n{rank_block}\n\n"
        f"User request: {prompt}"
    )

    img_b64 = base64.b64encode(png_bytes).decode("ascii")
    img_sha = hashlib.sha256(png_bytes).hexdigest()[:16]

    cache_payload = {
        "map_id": map_id,
        "tx_id": tx_id,
        "score_mode": score_mode,
        "model": model,
        "prompt": prompt,
        "img_sha": img_sha,
        "score_round": round(float(score), 2),
    }
    key = _cache_key(cache_payload)
    if use_cache:
        hit = _read_cache(key)
        if hit is not None:
            hit = dict(hit)
            hit["cached"] = True
            hit["model"] = model
            return hit

    client = OpenAI(api_key=api_key)
    t0 = time.time()
    # Luna/Terra are reasoning models: without effort=none/low, completion
    # budget can be spent on hidden reasoning and message.content stays empty.
    create_kwargs = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            },
        ],
        "max_completion_tokens": 1200,
        "reasoning_effort": "low",
    }
    try:
        resp = client.chat.completions.create(**create_kwargs)
    except Exception:
        # Older SDK / model snapshot may not accept reasoning_effort
        create_kwargs.pop("reasoning_effort", None)
        resp = client.chat.completions.create(**create_kwargs)
    elapsed = time.time() - t0
    raw = (resp.choices[0].message.content or "").strip() or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "summary": raw.strip(),
            "dead_zones": [],
            "why_this_site": [],
            "refine_suggestion": "",
        }
    if not isinstance(parsed, dict):
        parsed = {
            "summary": str(parsed),
            "dead_zones": [],
            "why_this_site": [],
            "refine_suggestion": "",
        }

    usage = None
    if resp.usage is not None:
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }

    result = {
        "map_id": map_id,
        "tx_id": tx_id,
        "score": float(score),
        "score_mode": score_mode,
        "model": model,
        "cached": False,
        "elapsed_sec": round(elapsed, 2),
        "usage": usage,
        "summary": parsed.get("summary", ""),
        "dead_zones": parsed.get("dead_zones") or [],
        "why_this_site": parsed.get("why_this_site") or [],
        "refine_suggestion": parsed.get("refine_suggestion") or "",
        "raw": parsed,
    }
    if use_cache:
        _write_cache(key, result)
    return result


def chat_about_result(
    *,
    message: str,
    plan_context: dict,
    png_bytes: bytes | None = None,
    history: list[dict] | None = None,
    mode: str = "auto",
) -> dict:
    """Scoped multi-turn chat locked to the current plan/coverage result."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not set. Add it to .env in the project root."
        )

    user_msg = (message or "").strip()
    if not user_msg:
        raise ValueError("message is required")

    model = route_model(mode)
    ctx = {
        "map_id": plan_context.get("map_id"),
        "headline": plan_context.get("headline"),
        "sites": plan_context.get("sites") or plan_context.get("ranking") or [],
        "baselines": plan_context.get("baselines"),
        "gt": plan_context.get("gt"),
        "selected_tx_id": plan_context.get("selected_tx_id"),
        "selected_site_label": plan_context.get("selected_site_label"),
        "score_mode": plan_context.get("score_mode"),
    }
    context_text = (
        "CURRENT RESULT CONTEXT (authoritative — do not invent beyond this):\n"
        + json.dumps(ctx, indent=2, default=str)
    )

    messages: list[dict] = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "system", "content": context_text},
    ]
    for turn in (history or [])[-6:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    user_content: list[dict] | str
    if png_bytes:
        img_b64 = base64.b64encode(png_bytes).decode("ascii")
        user_content = [
            {"type": "text", "text": user_msg},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
    else:
        user_content = user_msg
    messages.append({"role": "user", "content": user_content})

    client = OpenAI(api_key=api_key)
    t0 = time.time()
    create_kwargs = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": 900,
        "reasoning_effort": "low",
    }
    try:
        resp = client.chat.completions.create(**create_kwargs)
    except Exception:
        create_kwargs.pop("reasoning_effort", None)
        resp = client.chat.completions.create(**create_kwargs)
    elapsed = time.time() - t0
    reply = _strip_md_noise((resp.choices[0].message.content or "").strip())
    usage = None
    if resp.usage is not None:
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
    return {
        "reply": reply,
        "model": model,
        "elapsed_sec": round(elapsed, 2),
        "usage": usage,
        "scoped": True,
    }

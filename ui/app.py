"""
CoverageVLM Streamlit UI (Steps 3 + 4).

Requires the API:
  py -m uvicorn api.main:app --port 8000

Then:
  py -m streamlit run ui/app.py
"""

from __future__ import annotations

import io

import httpx
import streamlit as st

DEFAULT_API = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="CoverageVLM",
    layout="wide",
)


def api_base() -> str:
    return st.session_state.get("api_base", DEFAULT_API).rstrip("/")


def get_json(path: str, timeout: float = 30.0):
    r = httpx.get(f"{api_base()}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def post_json(path: str, body: dict, timeout: float = 300.0):
    r = httpx.post(f"{api_base()}{path}", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def get_bytes(path: str, timeout: float = 120.0) -> tuple[bytes, httpx.Headers]:
    r = httpx.get(f"{api_base()}{path}", timeout=timeout)
    r.raise_for_status()
    return r.content, r.headers


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("CoverageVLM")
    st.caption("Urban TX placement · UNet ranking · VLM explain")
    st.session_state["api_base"] = st.text_input("API base URL", DEFAULT_API)

    if st.button("Check API", use_container_width=True):
        try:
            health = get_json("/health", timeout=10.0)
            st.session_state["health"] = health
        except Exception as e:
            st.session_state["health"] = {"ready": False, "error": str(e)}

    health = st.session_state.get("health")
    if health:
        if health.get("ready"):
            st.success("API ready")
            meta = health.get("model") or {}
            st.write(f"device: `{meta.get('device')}`")
            if meta.get("val_l1") is not None:
                st.write(f"val L1: `{meta['val_l1']:.4f}`")
            ex = health.get("explain") or {}
            if ex.get("openai_key_set"):
                st.caption(
                    f"VLM: `{ex.get('default_model')}` → `{ex.get('vision_model')}`"
                )
            else:
                st.warning("OPENAI_API_KEY not set — explain disabled")
        else:
            st.error(health.get("error") or health.get("status") or "API not ready")

    st.divider()
    st.subheader("Rank settings")
    map_id = st.number_input("Map ID", min_value=0, max_value=700, value=0, step=1)
    top_k = st.slider("Top-K", min_value=1, max_value=20, value=5)
    score_mode = st.selectbox("Score mode", ["continuous", "hard"], index=0)
    pred_thr = st.number_input(
        "Pred threshold (hard mode)",
        min_value=0.0,
        max_value=255.0,
        value=100.0,
        step=1.0,
        disabled=(score_mode != "hard"),
    )
    run_rank = st.button("Rank sites", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.header("Transmitter site ranking")
st.write(
    "Pick a RadioMapSeer map, rank candidate TX sites with the trained Coverage UNet, "
    "inspect coverage, then ask the VLM to explain dead zones."
)

if run_rank:
    with st.spinner(f"Ranking map {map_id} (can take ~20s on CPU)..."):
        try:
            body = {
                "map_id": int(map_id),
                "top_k": int(top_k),
                "score_mode": score_mode,
                "pred_thr": float(pred_thr),
            }
            result = post_json("/rank", body)
            st.session_state["rank_result"] = result
            st.session_state["selected_tx"] = result["best_tx_id"]
            st.session_state.pop("explain_result", None)
        except Exception as e:
            st.error(f"Rank failed: {e}")
            st.info("Start the API first: `py -m uvicorn api.main:app --port 8000`")

result = st.session_state.get("rank_result")

if not result:
    st.info("Set options in the sidebar, then click **Rank sites**.")
    st.stop()

col_table, col_overlay = st.columns([1.1, 1.0], gap="large")

with col_table:
    st.subheader(f"Map {result['map_id']} · top {result['top_k']}")
    st.caption(
        f"score_mode=`{result['score_mode']}` · best TX=`{result['best_tx_id']}`"
    )
    rows = result["ranking"]
    st.dataframe(
        [
            {
                "rank": r["rank"],
                "tx_id": r["tx_id"],
                "score %": round(r["score"], 2),
                "x": r["x"],
                "y": r["y"],
            }
            for r in rows
        ],
        use_container_width=True,
        hide_index=True,
    )
    tx_options = [r["tx_id"] for r in rows]
    selected = st.selectbox(
        "Show coverage for TX",
        tx_options,
        index=tx_options.index(st.session_state.get("selected_tx", tx_options[0]))
        if st.session_state.get("selected_tx") in tx_options
        else 0,
    )
    st.session_state["selected_tx"] = selected
    load_cov = st.button("Load coverage overlay", use_container_width=True)

with col_overlay:
    st.subheader("Predicted coverage")
    if load_cov or st.session_state.get("coverage_tx") == selected:
        with st.spinner("Fetching overlay..."):
            try:
                q = (
                    f"/coverage?map_id={result['map_id']}"
                    f"&tx_id={selected}&score_mode={result['score_mode']}"
                )
                if result["score_mode"] == "hard" and result.get("pred_thr") is not None:
                    q += f"&pred_thr={result['pred_thr']}"
                png, headers = get_bytes(q)
                st.session_state["coverage_png"] = png
                st.session_state["coverage_tx"] = selected
                st.session_state["coverage_score"] = headers.get("X-Score")
            except Exception as e:
                st.error(f"Coverage failed: {e}")

    png = st.session_state.get("coverage_png")
    if png and st.session_state.get("coverage_tx") == selected:
        score = st.session_state.get("coverage_score")
        st.image(
            io.BytesIO(png),
            caption=f"TX {selected}" + (f" · score {score}" if score else ""),
            use_container_width=True,
        )
        st.caption("Grayscale = predicted gain · red mark = TX location · dark = buildings")
    else:
        st.info("Choose a TX and click **Load coverage overlay**.")


# ---------------------------------------------------------------------------
# Step 4 — Explain
# ---------------------------------------------------------------------------
st.divider()
st.subheader("VLM explanation")
st.caption(
    "Uses gpt-6-luna by default; choose Strong for gpt-6.1-terra. "
    "Identical asks are cached locally ($0)."
)

explain_mode = st.radio(
    "Model route",
    options=["auto", "strong"],
    format_func=lambda m: (
        "Default (gpt-6-luna)" if m == "auto" else "Strong visual (gpt-6.1-terra)"
    ),
    horizontal=True,
)
user_q = st.text_input(
    "Optional question",
    placeholder="e.g. Where are the worst dead zones and should I try another TX?",
)
run_explain = st.button("Explain this placement", use_container_width=True)

if run_explain:
    with st.spinner("Calling VLM (may take a few seconds)..."):
        try:
            body = {
                "map_id": int(result["map_id"]),
                "tx_id": int(selected),
                "score_mode": result["score_mode"],
                "pred_thr": float(result["pred_thr"] or 100.0),
                "mode": "strong" if explain_mode == "strong" else "auto",
                "prompt": user_q or None,
                "ranking": result["ranking"],
                "use_cache": True,
            }
            expl = post_json("/explain", body, timeout=180.0)
            st.session_state["explain_result"] = expl
        except Exception as e:
            st.error(f"Explain failed: {e}")
            st.info(
                "Ensure API was restarted after Step 4, and `.env` has OPENAI_API_KEY."
            )

expl = st.session_state.get("explain_result")
if expl:
    badge = "cached" if expl.get("cached") else "fresh"
    st.write(
        f"**Model:** `{expl.get('model')}` · **{badge}** · "
        f"{expl.get('elapsed_sec', '?')}s"
    )
    if expl.get("summary"):
        st.markdown(f"**Summary.** {expl['summary']}")
    if expl.get("why_this_site"):
        st.markdown("**Why this site**")
        for line in expl["why_this_site"]:
            st.markdown(f"- {line}")
    if expl.get("dead_zones"):
        st.markdown("**Dead / weak zones**")
        for line in expl["dead_zones"]:
            st.markdown(f"- {line}")
    if expl.get("refine_suggestion"):
        st.info(f"Refine idea: {expl['refine_suggestion']}")
    usage = expl.get("usage") or {}
    if usage:
        st.caption(
            f"Tokens: prompt={usage.get('prompt_tokens')} "
            f"completion={usage.get('completion_tokens')} "
            f"total={usage.get('total_tokens')}"
        )

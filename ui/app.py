"""
CoverageVLM — Tower placement planner (user-facing UI).

Requires API:
  py -m uvicorn api.main:app --port 8000

Then:
  py -m streamlit run ui/app.py
"""

from __future__ import annotations

import io

import httpx
import streamlit as st

DEFAULT_API = "http://127.0.0.1:8000"
DEMO_MAPS = [0, 1, 10, 20, 23, 42, 100]


st.set_page_config(
    page_title="CoverageVLM — Tower planner",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
      div[data-testid="stMetricValue"] { font-size: 1.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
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


def get_bytes(path: str, timeout: float = 120.0) -> bytes:
    r = httpx.get(f"{api_base()}{path}", timeout=timeout)
    r.raise_for_status()
    return r.content


def ensure_health() -> dict:
    if "health" not in st.session_state:
        try:
            st.session_state["health"] = get_json("/health", timeout=8.0)
        except Exception as e:
            st.session_state["health"] = {"ready": False, "error": str(e)}
    return st.session_state["health"]


def coverage_quality_label(score: float) -> str:
    if score >= 35:
        return "Stronger predicted coverage"
    if score >= 25:
        return "Moderate predicted coverage"
    return "Limited predicted coverage"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Tower planner")
    st.caption("Find where to place a radio tower in a city block.")

    health = ensure_health()
    if health.get("ready"):
        st.success("Planner ready")
    else:
        st.error("Backend offline")
        st.caption("Start API: `py -m uvicorn api.main:app --port 8000`")
        if health.get("error"):
            st.caption(str(health["error"])[:160])

    st.subheader("1. Choose a city map")
    map_choice = st.selectbox(
        "City map",
        options=DEMO_MAPS + ["Custom…"],
        format_func=lambda m: f"Map {m}" if m != "Custom…" else m,
        index=0,
    )
    if map_choice == "Custom…":
        map_id = int(st.number_input("Map number", min_value=0, max_value=700, value=0))
    else:
        map_id = int(map_choice)

    how_many = st.slider("How many site options?", min_value=1, max_value=5, value=3)
    find = st.button("Find best tower sites", type="primary", use_container_width=True)

    with st.expander("Advanced"):
        st.session_state["api_base"] = st.text_input(
            "API URL", st.session_state.get("api_base", DEFAULT_API)
        )
        if st.button("Recheck connection", use_container_width=True):
            st.session_state.pop("health", None)
            st.rerun()
        score_mode = st.selectbox(
            "Scoring",
            ["continuous", "hard"],
            index=0 if st.session_state.get("score_mode", "continuous") == "continuous" else 1,
            key="score_mode",
        )
        detail_explain = st.checkbox(
            "Detailed AI explanation (stronger model)",
            value=st.session_state.get("detail_explain", False),
            key="detail_explain",
        )

score_mode = st.session_state.get("score_mode", "continuous")
detail_explain = st.session_state.get("detail_explain", False)


# ---------------------------------------------------------------------------
# Hero + preview
# ---------------------------------------------------------------------------
st.markdown("## Plan your tower placement")
st.write(
    "Pick a city map. We’ll suggest the best candidate sites, show predicted coverage, "
    "and explain weak areas in plain language."
)

try:
    preview = get_bytes(f"/maps/{map_id}/buildings")
    st.image(
        io.BytesIO(preview),
        caption=f"City map {map_id} — buildings in dark gray",
        width=420,
    )
except Exception:
    st.info("Map preview unavailable until the API is running (with the latest code).")


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
if find:
    with st.spinner("Evaluating candidate tower sites… this can take ~20 seconds on CPU."):
        try:
            plan = post_json(
                "/plan",
                {"map_id": map_id, "top_k": how_many, "score_mode": score_mode},
                timeout=300.0,
            )
            st.session_state["plan"] = plan
            st.session_state["selected_site_idx"] = 0
            st.session_state.pop("coverage_png", None)
            st.session_state.pop("coverage_site", None)
            st.session_state.pop("explain_result", None)
        except Exception as e:
            st.error(f"Could not plan sites: {e}")
            st.caption("Restart API after the UI rebuild: `py -m uvicorn api.main:app --port 8000`")
            st.stop()

plan = st.session_state.get("plan")
if not plan:
    st.info("Choose a map, then click **Find best tower sites**.")
    st.stop()

sites = plan["sites"]
selected_idx = int(st.session_state.get("selected_site_idx", 0))
selected_idx = max(0, min(selected_idx, len(sites) - 1))
st.session_state["selected_site_idx"] = selected_idx


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(f"### Recommendation for map {plan['map_id']}")
st.success(plan.get("headline", "Sites ready."))

qs = "&".join([f"mark_x={s['x']}&mark_y={s['y']}" for s in sites])
try:
    marked = get_bytes(f"/maps/{plan['map_id']}/buildings?{qs}")
except Exception:
    marked = None

col_map, col_list = st.columns([1.15, 1.0], gap="large")

with col_map:
    st.markdown("#### Suggested locations")
    if marked:
        st.image(
            io.BytesIO(marked),
            caption="Colored pins = recommended sites (red = Site A / best)",
            use_container_width=True,
        )
    st.caption("Dark blocks are buildings. Pins are where a tower could go.")

with col_list:
    st.markdown("#### Your options")
    for i, s in enumerate(sites):
        is_sel = i == selected_idx
        quality = coverage_quality_label(float(s["score"]))
        btn_label = f"{'● ' if is_sel else ''}{s['site_label']} — {quality}"
        if st.button(btn_label, key=f"site_{i}", use_container_width=True):
            st.session_state["selected_site_idx"] = i
            st.session_state.pop("coverage_png", None)
            st.session_state.pop("coverage_site", None)
            st.session_state.pop("explain_result", None)
            st.rerun()

    site = sites[st.session_state["selected_site_idx"]]
    st.metric("Selected site", site["site_label"])
    st.write(
        f"**Position:** ({site['x']}, {site['y']})  ·  "
        f"**Model score:** {site['score']:.1f}  ·  {coverage_quality_label(site['score'])}"
    )

    base = plan.get("baselines") or {}
    if base:
        st.markdown("#### Why not guess?")
        rows = []
        for key in ("recommended", "map_center", "random"):
            b = base.get(key)
            if not b:
                continue
            rows.append(
                {
                    "Approach": b["name"],
                    "Model score": round(b["score"], 1),
                    "Relative": f"{b['vs_best_pct']:.0f}% of best",
                }
            )
        st.dataframe(rows, hide_index=True, use_container_width=True)

    gt = plan.get("gt")
    if gt:
        st.caption(
            f"On ground-truth radio maps, this pick reaches about "
            f"**{gt['pct_of_oracle']:.0f}%** of the best possible site "
            f"({gt['recommended_gt_pct']:.1f}% vs ideal {gt['oracle_gt_pct']:.1f}% outdoor coverage)."
        )


# ---------------------------------------------------------------------------
# Coverage + explain
# ---------------------------------------------------------------------------
st.markdown("---")
site = sites[int(st.session_state["selected_site_idx"])]
c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown(f"#### Coverage if you build at {site['site_label']}")
    if st.button("Show coverage for this site", type="primary", use_container_width=True):
        with st.spinner("Predicting coverage…"):
            try:
                q = (
                    f"/coverage?map_id={plan['map_id']}"
                    f"&tx_id={site['tx_id']}&score_mode={plan['score_mode']}"
                )
                png = get_bytes(q)
                st.session_state["coverage_png"] = png
                st.session_state["coverage_site"] = site["site_label"]
            except Exception as e:
                st.error(f"Coverage failed: {e}")

    png = st.session_state.get("coverage_png")
    if png and st.session_state.get("coverage_site") == site["site_label"]:
        st.image(io.BytesIO(png), use_container_width=True)
        st.caption(
            "Brighter free space = stronger predicted signal. "
            "Dark blocks = buildings. Red mark = tower."
        )
        st.write(
            "**How to read it:** bright neighborhoods are better served; "
            "dark streets/courtyards away from the red mark are weaker (dead zones)."
        )
    else:
        st.info("Click **Show coverage for this site** to preview signal strength.")

with c2:
    st.markdown("#### Ask the AI planner")
    st.caption("Plain-language explanation of weak areas and why this site.")
    q = st.text_input(
        "Your question (optional)",
        placeholder="Where is coverage weakest, and should I try another site?",
    )
    if st.button("Explain this site", use_container_width=True):
        with st.spinner("Writing explanation…"):
            try:
                expl = post_json(
                    "/explain",
                    {
                        "map_id": plan["map_id"],
                        "tx_id": site["tx_id"],
                        "score_mode": plan["score_mode"],
                        "pred_thr": float(plan.get("pred_thr") or 100.0),
                        "mode": "strong" if detail_explain else "auto",
                        "prompt": q
                        or (
                            "Explain for a city planner: where coverage is weak, "
                            "why this tower site helps, and one refine idea."
                        ),
                        "ranking": plan.get("ranking"),
                        "use_cache": True,
                    },
                    timeout=180.0,
                )
                st.session_state["explain_result"] = expl
            except Exception as e:
                st.error(f"Explain failed: {e}")
                st.caption("Restart the API: `py -m uvicorn api.main:app --port 8000`")

    expl = st.session_state.get("explain_result")
    if expl:
        if expl.get("summary"):
            st.markdown(f"**Overview.** {expl['summary']}")
        if expl.get("why_this_site"):
            st.markdown("**Why this location**")
            for line in expl["why_this_site"]:
                st.markdown(f"- {line}")
        if expl.get("dead_zones"):
            st.markdown("**Weaker / dead zones**")
            for line in expl["dead_zones"]:
                st.markdown(f"- {line}")
        if expl.get("refine_suggestion"):
            st.info(f"Next step: {expl['refine_suggestion']}")
        st.caption("saved answer" if expl.get("cached") else "new answer")

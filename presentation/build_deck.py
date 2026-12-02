#!/usr/bin/env python3
"""
CoverageVLM deck — dark Canva-inspired layouts (no repeated AI card grids).
Accent: teal + amber on near-black. Varied compositions per slide.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import nsmap
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "charts"
OUT = ROOT / "CoverageVLM_Demo_Presentation.pptx"
OUT_ALT = ROOT / "CoverageVLM_Explainable_Deck.pptx"

# Palette — editorial dark (not purple-on-white AI default)
BG = RGBColor(0x0B, 0x0B, 0x0D)
FG = RGBColor(0xF4, 0xF4, 0xF5)
MUTED = RGBColor(0xA1, 0xA1, 0xAA)
TEAL = RGBColor(0x5E, 0xEA, 0xD4)
AMBER = RGBColor(0xFB, 0xBF, 0x24)
LINE = RGBColor(0x27, 0x27, 0x2A)
SOFT = RGBColor(0x16, 0x16, 0x1A)


def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def txt(box, text, size=18, bold=False, color=FG, align=PP_ALIGN.LEFT, font="Calibri"):
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = font
    return tf


def para(tf, text, size=14, bold=False, color=MUTED, before=6, align=None):
    p = tf.add_paragraph()
    p.space_before = Pt(before)
    if align is not None:
        p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = "Calibri"
    return p


def rect(slide, left, top, w, h, fill=SOFT, line=None):
    sh = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, left, top, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
    return sh


def accent_bar(slide, left, top, w=Inches(0.08), h=Inches(0.55), color=TEAL):
    return rect(slide, left, top, w, h, fill=color)


def hairline(slide, left, top, w):
    return rect(slide, left, top, w, Pt(1.5), fill=LINE)


def add_img(slide, path: Path, left, top, width=None, height=None):
    if not path.exists():
        return None
    kw = {"left": left, "top": top}
    if width is not None:
        kw["width"] = width
    if height is not None:
        kw["height"] = height
    return slide.shapes.add_picture(str(path), **kw)


def ensure_charts():
    if not (CHARTS / "pct_oracle.png").exists():
        from make_charts import chart_pct_oracle, chart_train_journey, chart_gt_rank, chart_pipeline_simple

        chart_pct_oracle()
        chart_train_journey()
        chart_gt_rank()
        chart_pipeline_simple()


def build():
    ensure_charts()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ═══════════════════════════════════════════════════════════════════════
    # 1 TITLE — full-bleed brand, no boxes
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    rect(s, Inches(0), Inches(0), Inches(0.18), Inches(7.5), fill=TEAL)

    t = s.shapes.add_textbox(Inches(0.9), Inches(1.5), Inches(11.5), Inches(0.4))
    txt(t, "CSCI 6907  ·  LARGE LANGUAGE VISION MODEL  ·  GWU", size=12, color=MUTED)

    t = s.shapes.add_textbox(Inches(0.9), Inches(2.15), Inches(11.5), Inches(1.1))
    txt(t, "CoverageVLM", size=60, bold=True, color=FG)

    t = s.shapes.add_textbox(Inches(0.9), Inches(3.35), Inches(10.5), Inches(0.9))
    tf = txt(
        t,
        "Rank urban radio transmitters with a Coverage UNet,\nthen explain the plan with a scoped vision-language model.",
        size=18,
        color=MUTED,
    )

    hairline(s, Inches(0.9), Inches(4.5), Inches(4.5))

    t = s.shapes.add_textbox(Inches(0.9), Inches(4.75), Inches(11), Inches(1.0))
    tf = txt(t, "Swapnaneel Chatterjee  ·  G20936219", size=15, bold=True, color=FG)
    para(tf, "Prathi Patil Saralabettu  ·  G00000000", size=15, bold=True, color=FG, before=6)
    para(tf, "Final presentation  ·  write-up + code + live demo", size=12, color=MUTED, before=10)

    t = s.shapes.add_textbox(Inches(0.9), Inches(6.7), Inches(11), Inches(0.35))
    txt(t, "RadioMapSeer DPM   ·   Cerberus GPU   ·   gpt-6-luna / gpt-6.1-terra", size=11, color=MUTED)

    # ═══════════════════════════════════════════════════════════════════════
    # 2 PROBLEM — big statement + three short narrative beats (not card grid)
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.45))
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.4), Inches(11), Inches(0.45))
    txt(t, "The problem", size=14, bold=True, color=TEAL)

    t = s.shapes.add_textbox(Inches(0.7), Inches(1.0), Inches(12), Inches(1.4))
    txt(
        t,
        "Where should a radio transmitter go\nin a city full of buildings?",
        size=32,
        bold=True,
        color=FG,
    )

    # Left narrative column
    t = s.shapes.add_textbox(Inches(0.7), Inches(2.7), Inches(7.2), Inches(4.2))
    tf = txt(t, "TX means transmitter — a candidate antenna site.", size=15, bold=True, color=FG)
    para(
        tf,
        "RadioMapSeer gives each city map 80 fixed TX candidates and dense DPM gain maps "
        "(ground-truth radio fields). Buildings cast radio shadows, so the geometric center is rarely best.",
        size=14,
        color=MUTED,
        before=10,
    )
    para(tf, "Why heuristics fail", size=15, bold=True, color=AMBER, before=18)
    para(
        tf,
        "Center and random placement leave free-space dead zones. On held-out maps they reach only "
        "~70% of an oracle — the true best TX according to ground-truth scores.",
        size=14,
        color=MUTED,
        before=8,
    )
    para(tf, "Why not ask an LLM alone?", size=15, bold=True, color=AMBER, before=18)
    para(
        tf,
        "A vision-language model without a coverage predictor invents TX IDs and coordinates. "
        "We train a spatial model to place; language only explains that grounded plan.",
        size=14,
        color=MUTED,
        before=8,
    )

    # Right key-number stack (editorial, not identical cards)
    rect(s, Inches(8.5), Inches(2.7), Inches(4.2), Inches(4.0), fill=SOFT)
    t = s.shapes.add_textbox(Inches(8.8), Inches(2.95), Inches(3.6), Inches(0.35))
    txt(t, "AT A GLANCE", size=11, bold=True, color=TEAL)
    t = s.shapes.add_textbox(Inches(8.8), Inches(3.4), Inches(3.6), Inches(1.0))
    tf = txt(t, "80", size=40, bold=True, color=FG)
    para(tf, "candidate TX sites per map", size=12, color=MUTED, before=2)
    t = s.shapes.add_textbox(Inches(8.8), Inches(4.6), Inches(3.6), Inches(1.0))
    tf = txt(t, "~70%", size=36, bold=True, color=AMBER)
    para(tf, "center / random vs oracle", size=12, color=MUTED, before=2)
    t = s.shapes.add_textbox(Inches(8.8), Inches(5.7), Inches(3.6), Inches(0.8))
    tf = txt(t, "701", size=28, bold=True, color=FG)
    para(tf, "RadioMapSeer city maps", size=12, color=MUTED, before=2)

    # ═══════════════════════════════════════════════════════════════════════
    # 3 WHAT WE'RE DOING — pipeline image + short prose (no 3 equal cards)
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.45))
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.4), Inches(11), Inches(0.4))
    txt(t, "What we are doing", size=14, bold=True, color=TEAL)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.9), Inches(12), Inches(0.55))
    txt(t, "Train a coverage model. Plan towers. Explain — only this map.", size=26, bold=True, color=FG)

    add_img(s, CHARTS / "pipeline.png", Inches(0.5), Inches(1.65), width=Inches(12.3))

    # Three short paragraphs under pipeline — different widths, not boxed clones
    t = s.shapes.add_textbox(Inches(0.7), Inches(4.55), Inches(3.9), Inches(2.4))
    tf = txt(t, "01  Train Coverage UNet", size=14, bold=True, color=AMBER)
    para(
        tf,
        "Buildings + TX channel → predicted 256×256 gain map. Score all 80 sites by continuous free-space coverage, then rank.",
        size=13,
        color=MUTED,
        before=8,
    )

    t = s.shapes.add_textbox(Inches(4.85), Inches(4.55), Inches(3.9), Inches(2.4))
    tf = txt(t, "02  Multi-tower planner", size=14, bold=True, color=AMBER)
    para(
        tf,
        "No retrain. Greedy budget: add TX covering new free pixels, min distance, early-stop on coverage target. Plan A/B/C via different first seeds. Combine with pixel-wise max.",
        size=13,
        color=MUTED,
        before=8,
    )

    t = s.shapes.add_textbox(Inches(9.0), Inches(4.55), Inches(3.7), Inches(2.4))
    tf = txt(t, "03  Scoped VLM answers", size=14, bold=True, color=AMBER)
    para(
        tf,
        "Luna / Terra chat locked to this map + ranked plan. Dead zones & why these towers — never invent TX IDs or place towers alone.",
        size=13,
        color=MUTED,
        before=8,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 4 WHY UNET + TRADEOFFS — comparison rows (editorial)
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.45), color=AMBER)
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.4), Inches(11), Inches(0.4))
    txt(t, "Method choice", size=14, bold=True, color=AMBER)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.9), Inches(12), Inches(0.7))
    txt(t, "Why a Coverage UNet — and what we traded off", size=26, bold=True, color=FG)

    t = s.shapes.add_textbox(Inches(0.7), Inches(1.7), Inches(12), Inches(0.7))
    txt(
        t,
        "DPM labels are dense radio fields. We need a dense predictor so we can score any TX and max-combine multi-tower plans. "
        "UNet’s encoder–decoder + skip connections keep urban building edges.",
        size=15,
        color=MUTED,
    )

    rows = [
        ("UNet (ours)", "Dense gain maps → rank 80 TX; enables multi-tower max-combine", "Chosen"),
        ("CNN / ViT → 80 scores", "Possible, but loses the field the UI and VLM reason over", "Skip"),
        ("Classifier “best TX”", "One label only — no coverage overlay, weak explainability", "Skip"),
        ("VLM / GPT alone", "Invented coords; no calibrated % of oracle", "Explain only"),
        ("Physics ray-tracer", "Accurate but slow per site; we need a fast learned approximator", "Future hybrid"),
        ("Listwise ranker", "Better for exact top-5 — we approximated via stop metrics", "Next step"),
    ]
    y0 = Inches(2.55)
    for i, (name, why, tag) in enumerate(rows):
        y = y0 + Inches(i * 0.7)
        if i % 2 == 0:
            rect(s, Inches(0.7), y, Inches(11.9), Inches(0.62), fill=SOFT)
        t = s.shapes.add_textbox(Inches(0.9), y + Inches(0.12), Inches(2.6), Inches(0.4))
        txt(t, name, size=13, bold=True, color=FG if tag == "Chosen" else MUTED)
        t = s.shapes.add_textbox(Inches(3.6), y + Inches(0.12), Inches(7.0), Inches(0.4))
        txt(t, why, size=12, color=MUTED)
        t = s.shapes.add_textbox(Inches(10.7), y + Inches(0.12), Inches(1.7), Inches(0.4))
        txt(t, tag, size=12, bold=True, color=TEAL if tag == "Chosen" else AMBER if tag == "Next step" else MUTED)

    # ═══════════════════════════════════════════════════════════════════════
    # 5 TRAINING — timeline (not three identical tall cards)
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.45))
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.4), Inches(11), Inches(0.4))
    txt(t, "Training ×3 on Cerberus", size=14, bold=True, color=TEAL)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.9), Inches(12), Inches(0.55))
    txt(t, "Same UNet. Different selection pressure.", size=26, bold=True, color=FG)

    # Horizontal timeline line
    rect(s, Inches(1.2), Inches(2.35), Inches(10.8), Pt(3), fill=LINE)
    for i, x in enumerate([1.4, 5.5, 9.6]):
        circ = s.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.OVAL, Inches(x), Inches(2.15), Inches(0.4), Inches(0.4)
        )
        circ.fill.solid()
        circ.fill.fore_color.rgb = AMBER if i == 2 else TEAL
        circ.line.fill.background()

    # v1
    t = s.shapes.add_textbox(Inches(0.7), Inches(2.85), Inches(3.8), Inches(4.0))
    tf = txt(t, "v1  Reconstruction", size=16, bold=True, color=FG)
    para(tf, "Stop on val L1", size=12, bold=True, color=TEAL, before=6)
    para(tf, "Full RadioMapSeer · ~33 min V100", size=12, color=MUTED, before=8)
    para(tf, "Best val L1 ≈ 0.074", size=13, bold=True, color=FG, before=10)
    para(
        tf,
        "Heatmaps looked good. Ranking the #1 TX vs oracle was still weak — L1 ≠ placement quality.",
        size=13,
        color=MUTED,
        before=8,
    )

    # v2
    t = s.shapes.add_textbox(Inches(4.8), Inches(2.85), Inches(3.8), Inches(4.0))
    tf = txt(t, "v2  % of oracle stop", size=16, bold=True, color=FG)
    para(tf, "stop_metric = rank_pct_opt", size=12, bold=True, color=TEAL, before=6)
    para(tf, "Free-space L1 + cov aux 0.2 · ~170 min", size=12, color=MUTED, before=8)
    para(tf, "Test ≈ 76.1% of oracle", size=13, bold=True, color=AMBER, before=10)
    para(
        tf,
        "GT rank ≈ 30.6/80 · top-5 ≈ 9.9%. Beat center/random (~70%). Still wanted better exact top-5.",
        size=13,
        color=MUTED,
        before=8,
    )

    # v3
    t = s.shapes.add_textbox(Inches(8.9), Inches(2.85), Inches(3.8), Inches(4.0))
    tf = txt(t, "v3  Top-5 stop  ★ demo", size=16, bold=True, color=FG)
    para(tf, "Resume v2 · rank_top5", size=12, bold=True, color=AMBER, before=6)
    para(tf, "Not from scratch — continue weights", size=12, color=MUTED, before=8)
    para(tf, "Test ≈ 79.7% of oracle", size=13, bold=True, color=AMBER, before=10)
    para(
        tf,
        "GT rank ≈ 27.2 · top-5 ≈ 12.7%. API default checkpoint. Exact top-5 still hard (random ≈ 6%).",
        size=13,
        color=MUTED,
        before=8,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 6 RESULTS — big chart
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.4), color=AMBER)
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.35), Inches(8), Inches(0.35))
    txt(t, "Results", size=14, bold=True, color=AMBER)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.75), Inches(7), Inches(0.5))
    txt(t, "Percent of oracle on held-out test", size=24, bold=True, color=FG)

    add_img(s, CHARTS / "pct_oracle.png", Inches(0.4), Inches(1.4), width=Inches(8.3))

    # Side explainer
    t = s.shapes.add_textbox(Inches(8.9), Inches(1.5), Inches(3.9), Inches(5.3))
    tf = txt(t, "How to read this", size=15, bold=True, color=FG)
    para(tf, "GT % / % of oracle", size=13, bold=True, color=AMBER, before=14)
    para(
        tf,
        "Score(our TX) ÷ score(best GT TX) × 100. 100% = we picked the true best site on that map.",
        size=13,
        color=MUTED,
        before=6,
    )
    para(tf, "Test protocol", size=13, bold=True, color=AMBER, before=16)
    para(
        tf,
        "71 maps never used as the training objective. Continuous free-space scoring (buildings ignored).",
        size=13,
        color=MUTED,
        before=6,
    )
    para(tf, "Headline", size=13, bold=True, color=TEAL, before=16)
    para(
        tf,
        "v3 reaches ~79.7% — clear lift over center/random near 70%, and over v2’s 76.1%.",
        size=13,
        color=MUTED,
        before=6,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 7 RESULTS 2 — journey + GT rank charts
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.4))
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.35), Inches(11), Inches(0.35))
    txt(t, "Results — ranking detail", size=14, bold=True, color=TEAL)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.75), Inches(12), Inches(0.45))
    txt(t, "Training lifts quality; exact top-5 stays hard", size=22, bold=True, color=FG)

    add_img(s, CHARTS / "train_journey.png", Inches(0.35), Inches(1.35), width=Inches(7.0))
    add_img(s, CHARTS / "gt_rank.png", Inches(7.3), Inches(1.45), width=Inches(5.6))

    t = s.shapes.add_textbox(Inches(0.7), Inches(6.15), Inches(12), Inches(0.95))
    tf = txt(
        t,
        "Top-5 ≈ 12.7% looks low — and we say so. Random over 80 sites is ~6%. We are ~2× chance, but exact-ID retrieval "
        "is not solved. Near-tied sites can miss top-5 while still scoring ~80% of oracle. Next: listwise ranking loss.",
        size=13,
        color=MUTED,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 8 SCOPED VLM — statement slide (minimal)
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    rect(s, Inches(0), Inches(0), Inches(13.333), Inches(0.12), fill=TEAL)

    t = s.shapes.add_textbox(Inches(1.2), Inches(1.6), Inches(10.8), Inches(0.4))
    txt(t, "VISION-LANGUAGE LAYER", size=12, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    t = s.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(1.6))
    txt(
        t,
        "The VLM answers only about this map\nand this ranked plan.",
        size=32,
        bold=True,
        color=FG,
        align=PP_ALIGN.CENTER,
    )

    t = s.shapes.add_textbox(Inches(2.0), Inches(4.1), Inches(9.3), Inches(2.0))
    tf = txt(
        t,
        "gpt-6-luna (default) · gpt-6.1-terra (vision-hard)",
        size=15,
        bold=True,
        color=AMBER,
        align=PP_ALIGN.CENTER,
    )
    para(
        tf,
        "Dead zones · why these towers · refine ideas — yes.\nInvented TX IDs · off-topic · placing towers alone — hard refuse.",
        size=15,
        color=MUTED,
        before=14,
        align=PP_ALIGN.CENTER,
    )
    para(
        tf,
        "Course fit: perception model places  →  language explains.",
        size=14,
        bold=True,
        color=FG,
        before=16,
        align=PP_ALIGN.CENTER,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 9 CONCLUSION + FUTURE + DEMO
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent_bar(s, Inches(0.7), Inches(0.4), color=AMBER)
    t = s.shapes.add_textbox(Inches(0.95), Inches(0.35), Inches(11), Inches(0.35))
    txt(t, "Wrap", size=14, bold=True, color=AMBER)
    t = s.shapes.add_textbox(Inches(0.7), Inches(0.8), Inches(12), Inches(0.5))
    txt(t, "Conclusion, future work — then live demo", size=26, bold=True, color=FG)

    # Conclusion strip
    t = s.shapes.add_textbox(Inches(0.7), Inches(1.55), Inches(12), Inches(1.6))
    tf = txt(t, "What we showed", size=16, bold=True, color=TEAL)
    para(
        tf,
        "Urban TX placement needs a learned coverage field, not center-guesses or LLM invention. "
        "Three Cerberus runs moved us from reconstruction (v1) to ranking-aware checkpoints (v2/v3). "
        "Demo model: ~79.7% of oracle on 71 test maps, beating ~70% baselines. Scoped Luna/Terra explain the plan.",
        size=14,
        color=MUTED,
        before=8,
    )

    # Future — two columns of short lines, not bullet clones of earlier slides
    hairline(s, Inches(0.7), Inches(3.35), Inches(12))
    t = s.shapes.add_textbox(Inches(0.7), Inches(3.55), Inches(5.8), Inches(1.8))
    tf = txt(t, "Future work", size=15, bold=True, color=AMBER)
    para(tf, "Listwise / ranking loss to lift exact top-5", size=13, color=MUTED, before=8)
    para(tf, "Faster batched TX inference on GPU", size=13, color=MUTED, before=5)
    para(tf, "Richer multi-tower search beyond greedy", size=13, color=MUTED, before=5)
    para(tf, "Optional custom maps (needs candidates + labels)", size=13, color=MUTED, before=5)

    t = s.shapes.add_textbox(Inches(7.0), Inches(3.55), Inches(5.8), Inches(1.8))
    tf = txt(t, "Deliverables", size=15, bold=True, color=AMBER)
    para(tf, "Write-up: problem, LLVM(s), implementation, eval", size=13, color=MUTED, before=8)
    para(tf, "Code repo (weights & dataset not in public git)", size=13, color=MUTED, before=5)
    para(tf, "Functional demo — Next.js + FastAPI + v3 UNet", size=13, color=MUTED, before=5)

    # Big CTA
    rect(s, Inches(0.7), Inches(5.55), Inches(11.9), Inches(1.4), fill=SOFT)
    t = s.shapes.add_textbox(Inches(1.0), Inches(5.75), Inches(11.3), Inches(1.1))
    tf = txt(t, "Live demo next  →", size=28, bold=True, color=FG, align=PP_ALIGN.CENTER)
    para(
        tf,
        "Map → budget → Plan A–E → combined coverage → ask the scoped VLM",
        size=14,
        color=MUTED,
        before=8,
        align=PP_ALIGN.CENTER,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # 10 THANKS / Q&A
    # ═══════════════════════════════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s)
    rect(s, Inches(0), Inches(0), Inches(0.18), Inches(7.5), fill=AMBER)

    t = s.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(0.9))
    txt(t, "Thanks — questions after the demo", size=34, bold=True, color=FG, align=PP_ALIGN.CENTER)

    t = s.shapes.add_textbox(Inches(0.9), Inches(3.5), Inches(11.5), Inches(1.4))
    tf = txt(t, "Swapnaneel Chatterjee  ·  G20936219", size=16, bold=True, color=FG, align=PP_ALIGN.CENTER)
    para(tf, "Prathi Patil Saralabettu  ·  G00000000", size=16, bold=True, color=FG, before=8, align=PP_ALIGN.CENTER)
    para(tf, "CSCI 6907 — Large Language Vision Model", size=13, color=MUTED, before=14, align=PP_ALIGN.CENTER)

    t = s.shapes.add_textbox(Inches(0.9), Inches(5.5), Inches(11.5), Inches(0.8))
    txt(
        t,
        "TX = transmitter candidate   ·   GT % = score vs best labeled site   ·   Oracle = true best TX",
        size=12,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    try:
        prs.save(OUT)
        print(f"Wrote {OUT}")
    except PermissionError:
        prs.save(OUT_ALT)
        print(f"Wrote {OUT_ALT} (original locked)")


if __name__ == "__main__":
    build()

# CoverageVLM course presentation

## File
- `CoverageVLM_Demo_Presentation.pptx` — dark Canva-inspired deck (regenerate below)
- `charts/` — result graphs (`make_charts.py`)
- Live UI is **not** in the deck — demo runs on the laptop after the wrap slide

## Slide outline (10)
1. Title  
2. Problem (TX, oracle, why not LLM-alone)  
3. What we are doing (pipeline + UNet / multi-tower / scoped VLM)  
4. Why UNet + tradeoffs  
5. Training ×3 timeline (v1 → v2 → v3)  
6. Results — % of oracle chart  
7. Results — journey + GT rank charts  
8. Scoped VLM statement  
9. Conclusion · future · live demo CTA  
10. Thanks / Q&A  

## Regenerate
```powershell
py presentation\make_charts.py
py presentation\build_deck.py
```

## Design notes
- Near-black + teal/amber accents (not purple card grids)
- Varied layouts: brand title, narrative + stats, pipeline, comparison rows, timeline, charts, statement, CTA

# Command for the slide-making agent

Copy everything between the lines into your slide agent.

---

Build a presentation from the files in this folder.

**Inputs**
- `slides_content.md`: the slide-by-slide content, in order. Follow it. Do not add, drop or reorder slides, and do not invent numbers. Every figure and table you need is in `figures/` and `tables/`.
- `figures/`: PNG for slides, PDF for vector. Use PNG unless the tool supports PDF.
- `tables/`: CSV (clean, use these) and `.tex` (reference only). Render tables as native, editable slide tables, not screenshots.
- Items marked **[CHECK]** in `slides_content.md` are open questions for the presenter. Keep a visible but small "TO CONFIRM" note on those slides' speaker notes, not on the slide face.

**Audience and tone**
- A university professor in a data-analysis / banking-ML setting. Plain language, no heavy maths, no formulas on slides.
- The talk is about 20 to 25 minutes. About 21 main slides plus an appendix; keep appendix slides after the last main slide.

**Design rules**
- 16:9. One message per slide; the slide title is the message (a short sentence), taken from the headings in `slides_content.md`.
- Maximum about 5 bullets per slide, about 12 words per bullet. Put extra detail into **speaker notes**, using the "Speaker note" lines and any detail from `slides_content.md` that does not fit.
- Section divider slides are not needed; show the section name (Buildup, What we had, What we did, What we got, Limits) as a small tag in the corner of each slide.
- Colour: colourblind-safe palette. Use one colour for "our method (FWDT)", one for baselines, grey for reference. Keep colours consistent across all slides.
- Fonts: sans-serif, body at least 18 pt, table text at least 14 pt.
- Figures: no in-image titles exist, so place a short caption under each. For multi-panel figures, label the panels in the caption: left to right Base, IV, V (cost figures: Base, II, III, V). Show at most one figure per slide, at least half the slide width.
- Tables: highlight the best label-free value in each column in bold. Leave the "Labelled" row visually separate (it uses real outcomes and is a reference, not a competitor).
- Do not use `fig_cost_by_policy` or `fig_cost_sensitivity` on main slides; use the cost and fairness tables as the slide content says.
- Footers: slide number only. No logos.

**Honesty rules (important)**
- Show every limitation exactly as written on the Limitations slide; do not soften them.
- Where the content says "no significance test was run", "not confirmed on BAF" or "cause not established", keep those words on the slide.
- Do not describe BAF as "real bank data"; use "realistic public banking benchmark".
- Do not add numbers, claims, citations or images that are not in these files.
- The talk explains the paper only: no slides about reviews, rejection or future work.

**Output**
1. A `.pptx` file named `drift_monitors_presentation.pptx`.
2. A short list of anything you could not do exactly as specified (missing visual, table too wide, etc.).
3. Speaker notes filled for every slide (2 to 4 sentences, plain spoken language).

---

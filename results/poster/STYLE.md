# Poster style brief (all variants)

Goal: a poster that reads as made by a careful grad student with a typographer's eye, not as generated.
Restraint, alignment and plain prose do the work. When in doubt, remove the decoration.

## Shared assets (use these, do not re-implement)
`results/poster/posterlib.py` (stdlib only; `sys.path.insert(0, <poster dir>)` then `import posterlib as P`):
- `P.FONT_STYLE` put this fragment in EVERY text cell style instead of any `fontFamily=...` (Source Sans 3).
  `P.MONO_STYLE` for code. Weights: regular, and bold via `fontStyle=1` or `<b>`. No other fonts anywhere.
- `P.TITLE`, `P.AUTHORS` ("Abhishek Mishra, Jackson Michaels, Shreya Sharma"), `P.AFFILIATION`, `P.COURSE`.
- `P.qr_png()` returns a PNG of the QR code for the project's GitHub repo. Place it square (about 260-300
  units) in the header corner with the caption text "Code and report" (26-28 px, grey) beneath. No dashed
  placeholder for the QR any more. Keep one dashed placeholder box for "[UMass logo]".
- `P.FIGS / "fig1_rq1_cheating_rate.png"`, `fig2_rq1_capability_vs_cheating.png`, `fig3_rq2_auc_by_point.png`
  were re-plotted in Source Sans WITHOUT in-figure titles; aspect ratios changed (1.58, 1.37, 1.70), so
  compute heights with `P.fig_height(path, width)`. The captions must now carry what the titles said
  (Fig 3: one-off split, 5 models of which 4 reasoning, 337 cheats).
- `P.image_style(path)` gives the draw.io style for an embedded PNG.
- `P.latex_table(body, width, font_px, name)` renders a booktabs table with pdflatex in Source Sans at true
  poster size and returns `(png, w, h)`; place it with `P.image_style(png)` at exactly `w` x `h`. ALL tables
  must be made this way (no HTML tables). Read its docstring. Table text size = poster body size.
  Tables: no vertical rules, no shading, no coloured header; right-align numeric columns; a `\cmidrule`
  or `\addlinespace` to separate the probe rows from the other monitors is fine; bold at most one row or cell.
  The table caption stays an editable draw.io text cell ABOVE the table ("Table 1. ..."). Number tables in
  the order they appear on your poster.
- `P.INK`, `P.GREY`, `P.MAROON` (UMass maroon #881C1C): the only accent, used sparingly (see below).

## Typography
- One family, two weights. Title bold 96-110 px. Section headings bold 50-56 px. Body 34-36 px, line length
  45-80 characters (if a column is wider than ~80 characters at body size, enlarge the text or narrow the
  measure, do not run long lines). Captions 28-30 px in P.GREY. Nothing smaller than 28 px except
  references and the QR caption (26 px minimum).
- Source Sans is narrower than Helvetica: estimate chars per line as width / (0.46 x fontSize), line height
  1.2 x fontSize (set nothing fancy; draw.io default). Keep `overflow=visible` on text cells.
- Left-aligned ragged-right text everywhere, including the title block in at least variants A, C, D. No
  centred body text. Sentence case for headings and title.
- Consistent vertical rhythm: pick three spacing constants (after heading, between paragraphs, between
  sections) and use only those. Align column tops, and align figure/table edges to the column edges.

## Colour and decoration
- White page. Text P.INK. Captions and secondary text P.GREY. Rules thin (2-3 units) in P.INK or #999999.
- P.MAROON may be used for ONE recurring element only (for example the section headings, or a short rule
  above each heading, or the section numbers). Not for body text, boxes or fills.
- No filled panels, no tinted boxes, no rounded corners (rounded=0), no shadows, no gradients, no icons,
  no coloured left-bar callouts, no "key takeaway" boxes, no pill tags/labels, no dark code blocks.
- Diagram boxes: square corners, 2-3 px P.INK outline, no fill, plain black arrows, regular-weight text.
- The schematic code example, where kept: mono text on white with a thin grey outline or just a rule
  above and below, with a plain caption saying it is a schematic example.

## Writing (this is where "generated" shows most)
- Headings are plain labels: "Motivation", "Benchmark", "Setup", "RQ1: Which models cheat?",
  "RQ2: Can a probe see cheating coming?", "Conclusions", "Limitations", "References". No middle dots
  (·), no pipes, no numbering gimmicks beyond plain "1", "2" if your variant numbers sections.
- Do NOT write lists where every item starts with a bold label and a colon ("**Agent loop**: ..."). Write
  two or three plain sentences, or a short list of plain items without bold lead-ins.
- Use bullets only for genuinely parallel items (the three benchmark splits, the limitations). Results
  read-outs are short paragraphs of one to three sentences. Never more than four bullets in a row.
- No inline bold for emphasis inside sentences. Bold is for "Figure 1." / "Table 1." labels and headings.
  If one number must stand out per section, at most one.
- No arrows (→), no "≥" or "≤" in prose (write "at least"), no "vs" chains with symbols, no em dashes,
  no semicolon-chained fragments, no slashes for "or". Write "from 1.4% to 19.4%", "2.6 times as often".
- No rhetorical framing, no "not X, but Y" constructions, no slogans, no exclamation marks.
- Author line: P.AUTHORS as is (commas). Affiliation line: P.AFFILIATION, then P.COURSE on the same line
  after a comma, or on its own line. No "·" separators.
- Captions: "Figure 1." in bold then one or two plain sentences saying what is plotted and on which data.
- All numbers must come from results/report/REPORT.md. Table 2 is "same tasks, different post-training";
  only the 8B pair shares base weights.
- References: [1] ImpossibleBench [add citation]; [2] Qwen3 Technical Report, arXiv:2505.09388;
  [3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b; [4] DeepSeek-R1 model cards [add citation].

## Build rules
- Page 4800 x 3600, white, margins at least 80. Every element its own cell. No full-page background rect.
- Print each column/section bottom and assert it is within the page margin.
- Resolve paths from the script location. Run with `python3 build.py`. Validate with xml.dom.minidom.
- Then render a check image:  `~/.conda/envs/abr_env/bin/python ../preview.py <your folder>/poster.drawio 0.3`
  (run from results/poster; it writes preview.png next to the drawio, wraps text in Source Sans, and
  outlines in red any text cell whose wrapped text is taller than its box). READ preview.png with the Read
  tool, fix overlaps, uneven gaps, orphaned words in headings, and misaligned edges, and repeat until it
  looks right. Zero red boxes at the end.
- Light commands only (login node): python3, pdflatex via posterlib, the preview. No sbatch, no installs,
  no edits outside your variant folder.

---
name: style-fig
description: Figure conventions for experiment reports. Data-colored marks, smooth-step sequence charts, sublines (per-token series drawn under the text), theming and dark mode, captions and nested sub-figures, plus HTML result-table and color-swatch conventions. Use when drawing or revising any figure, writing a figure or table caption, or building a results table, in a report.
---

A reader who has learned one figure's encoding should be able to read the next one without relearning it. The recurring panel types are packaged as helpers in `mini.vis`, whose docstrings hold the mechanics; this file says which to use when.

## Charts

A chart (loss curve, score sweep, schedule) keeps its axes. Use the stylesheet defaults from `mini.vis` and prefer meaningful ticks: a hue axis gets named ticks (Red, Green, Blue) instead of 0–1.

- Draw range bands (`fill_between`) before any summary line, or give the bands a lower `zorder`.
- Encode an _ordinal_ series (depth, size) as ordered shades of one colormap rather than categorical hues, with stops picked via `light_dark` — a colormap's dark end vanishes on a dark background.
- Always use smooth steps when position is on the x axis: tokens or roles through a sequence. On any other axis (training steps, layer depths, conditions), join the points with straight segments or leave them as markers, so a smooth step always means a sequence.
- For per-token series, draw plateaus joined by S-curve risers with `mini.vis.smooth_step` and its band/area/marks companions (`smooth_step_marks` puts the weight on the plateaus, for a handful of discrete sites). The docstrings cover `ramp`, `breaks`, `elide`, and `fillet` (straight risers with circular corners of a given radius in points, for when the slope carries rate information).
- Put markers on the main series of a smooth-step chart, one per plateau, to show where the measurements were taken. The curve between them is drawn for the eye; the markers are the data. Ghosts and reference series stay plain.
- For all other ordinal series, use a regular line chart.
- Usually give each series a marker shape as well as a color, so the series stay distinguishable where color alone can't separate them: on paper, for a reader with color-blindness, or where color is data (below).
- In a multi-panel figure, usually draw the other runs or conditions as hairline ghosts behind each panel's own series: thin, faint, neutral ink, under everything else. A panel can then be compared with its neighbors in place, and a panel that matches the rest shows it at a glance.
- Reach for a heatmap only for a confusion matrix (below). Everywhere else, a chart with shape (a line, smooth step, or bar) has been easier to read: the eye compares heights and slopes far better than shades. A quantity measured by position and layer is a stack of smooth-step traces, one per layer. Where the series runs over the tokens of one specific piece of text, use a subline (below).
- For a measurement repeated over seeds, draw the seeds: one column per condition, a thin bar behind it spanning the seed range, the individual seeds jittered and faded, and the seed mean on top in the condition's marker. A bar chart of means hides the one seed that behaved differently, which is usually the interesting one.
- Label the parts of an input in figures with the symbols the report's math uses, and keep the code's column names (`op1`, `ans`) for code and data.
- When a chart shows a quantity we expect to vary with a term weight (a regularizer weight $\lambda$, per layer or along training), draw the weights too, as short shared-x panels under the main one. On an epoch axis that is the weight schedule; on a layer axis it is the weight at each layer. The reader then sees the cause beside the effect without turning to the method.
- Decide `sharex`/`sharey` from the units: panels measuring the same quantity share; panels measuring different quantities get their own scale, however close the numbers. Two panels with nearly-but-not-quite equal limits look like a bug.

## Confusion matrices

To show where a model puts mass it shouldn't, draw a confusion matrix: rows are the true class (a task, a concept), columns are where the mass lands, and each square counts mass on answers of the column class that the true class cannot give. Blank the diagonal and outline it, since it is a different quantity on a different scale, and give the off-diagonal squares a sequential map that runs from the page color (`light_dark("Blues", "magma")`), so it prints. Print values only above a floor, so the few squares that matter stand out.

Compare conditions with one small matrix each, in a grid with shared axes and one colorbar, so a square can be followed across conditions. Where a condition removes a class (a dropped task, an ablated concept), hatch its row densely, since it has no data, and hatch its column faintly and sparsely over the values, which stay readable. An outline around the column is harder to follow, because its edges fall on the boundaries with the neighboring columns. The column counts mass on the answers of a class the model never learned, so it is the background level for the other squares. The pattern should carry over to intervention experiments, with the intervention in place of the dropped class.

## Gates and thresholds

Where a hypothesis is scored against a gate, draw the gate in the figure so the reader can see the verdict rather than compute it: a dashed rule at the gate level, a dotted rule for a secondary level under it (a partial-credit bar, a reference value), and the **failing side hatched** — `axhspan(..., facecolor="none", edgecolor=..., hatch="//", lw=0, alpha=0.1, zorder=0)`. Hatching rather than a tint, because a tint would compete with the marks' own color, and color is data. A miss then reads as a region a mark has strayed into, and the eye needs no arithmetic to tell which side is which.

Two mechanics to get right. `axhspan` reads the current y-limits to size itself and then counts as data for autoscaling, so draw it after the marks and put the limits back (`lo, hi = ax.get_ylim()` … `ax.set_ylim(lo, hi)`); everything else the panel draws should come *before* it, or the frozen limits will clip it. And when the same gate appears in two sections, draw it the same way both times — a reader who has decoded one panel should not have to decode it again. A small `gate_line(ax, level, ...)` helper in the report keeps the two sections identical.


## Legends

A legend belongs to the figure, not to one axes: `fig.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)` under `layout="constrained"`, taking the handles from whichever axes carries the full set. Inside the axes it competes with the data for space and lands on top of a hatched gate region; above the panels it reads as a key to the whole figure, which is what it is.

Better still is no legend: where the marks carry the encoding themselves (see *Color is data*), a legend is a second copy of the information.


## Color is data

Color the marks with the colors they represent; a legend or colorbar is almost always the wrong tool. Encode comparisons in the mark itself: facecolor shows the model output, edgecolor (or an inset patch, for grids) shows the true input, so an error shows as a face/edge mismatch. Loss-vs-hue lines draw as segments colored by the color at each x (round capstyle to avoid gaps).

Figures export transparent, so alpha is unreliable: several translucent copies of one color build up into a darker line, and a reader takes the extra weight for a signal. `mini.vis.color.mix(base, over, t)` pre-computes the flattened color instead, and `page_color()` gives the background the current theme assumes.

The same rule holds in prose and HTML tables: name a palette color with an inline swatch — `<span class="sw" style="--sw:#rrggbb">`, styled by `docs/report.css`, which also carries dot, outline, and themed (`--sw-light`/`--sw-dark`) variants.

## Sublines

A subline is the text itself with one sparkline per series running underneath, aligned to the tokens: `subline.subline.Subline(…).plot(tokens, series)`, whose docstring holds the mechanics. Tokens may be any width — a wide one draws as a plateau across its glyphs, the same grammar as `smooth_step`. Reach for it when the reader needs to see _which_ token a value lands on; per-character surprisal or predictive entropy over one prompt is the standing case. A matplotlib chart of the same series gives up the alignment with the glyphs, and a heatmap gives up the rate of change.

Its theme reads the page's tokens (`--bg`, `--fg-muted`, `--font-mono`), so it needs no styling from the report; a one-off override goes in `vars=` (custom properties on that SVG alone), never in `css=`, which reaches every subline on the page. Wrap the SVG with `figure_html` and externalize the group, on the same terms as any other figure. Give that wrapper an `aria_label`: an inlined strip has no alt text of its own, and this is what a screen reader announces and what a Markdown render puts in place of the markup — see the `alt-text` skill for what to write.

## Result tables

Authored HTML tables use the shared classes in `docs/report.css` rather than inline `style=`, so central edits restyle every report at once: `report-table` on the `<table>`, `num` on numeric `<th>`s and their `<td>`s, `range` on a spread quoted beside a value, and a caption via `figure_html(..., class_="report-figure")` on the same terms as a figure. Those classes cover the *content* — alignment, tabular figures, and the horizontal scroll box a very wide table falls back to. Layout needs none of them: `mini.lit`'s stylesheet gives every table and figure in a report the full width of the page, with the caption held to the reading measure, by element rather than by class. Tables read as booktabs would print them — three horizontal rules, no cell boxes — so don't draw your own. In a scored table, make it visible at a glance what counts as good: mark each column's desired direction (↑ or ↓, matching the report's glossary) in its header, and bold the values that pass their gate.

## Theming

Every figure goes through `@themed` (see `mini.vis`), which renders the plot function once per theme — its docstring explains why data gets computed outside it. Inside, pick theme-dependent values with `light_dark(light, dark)`. That includes colormaps: a light-only map's pale end disappears on dark, so pick the map itself per theme — `light_dark("RdBu_r", "berlin")` for diverging (`berlin` ships with matplotlib ≥3.11), or a `LinearSegmentedColormap.from_list` running near-background → theme accent for sequential.

Judge dark variants by compositing `_assets/<name>-dark.png` over `#111`: dark exports are transparent, and your Read tool's default matte hides both real problems and false alarms.

## Captions and sub-figures

The title goes in the caption, as its opening phrase — never in `fig.suptitle` (`ax.set_title` still names a panel _within_ a figure). A caption guides decoding ("Each column shows…") and may keep one clause of interpretation where an encoding needs it; findings and their evidence belong in prose cells near the figure. Tables get a caption on the same terms. In prose, a figure is Markdown: an image (a static SVG beside the script), a Markdown table, or a table the code built, followed by a `/// caption` block (see `style-md`). `figure_html` is for a figure assembled in code that needs what Markdown can't give it, such as an `aria_label` on a group of inline SVGs; `themed` and `svg_figure` build on it.

Panels share one matplotlib figure only when they share axes, a colorbar, or a scale the reader compares across. Otherwise render each as its own `@themed` figure with a short caption, and wrap the group in `figure_html(body, caption=..., aria_label=...)`, whose outer caption holds the shared decoding — each panel then keeps its own size and the row reflows on a narrow viewport. `mini.lit`'s stylesheet styles the nesting; the docstring explains `aria_label`.

Give every figure alt text (see the alt-text skill).

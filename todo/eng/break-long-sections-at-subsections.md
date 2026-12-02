---
status: open
tags: [print, reports]
opened: 2026-12-02
---
# Break long sections at their subsections in prints

A print puts each H2 section on its own page (`break-before: page` in `docs/report.css`), and `src/mini/report_print.py` grows the page until every section fits, up to `MAX_PAGE_MM` (5080 mm). That suits our reports, whose sections are short. But a long section makes one very tall page, which is awkward to scroll on a reMarkable. The first case was a print of a paper converted from its arXiv TeX source: one of its sections came out about 3.7 m tall.

Long sections could break at their H3 subsections too. One way: after `tall_sections` measures each section, mark the H3s inside any section past some threshold (a few A4 heights, say) with a class that turns on `break-before: page`, then print as now. A short section would keep its subsections together on one page, so only long sections change. The first H3 is an exception when only a little text comes before it (a sentence or two under the H2): a break there would leave that text alone on a near-empty page, so the first subsection stays on the page with the section heading. The threshold could follow the reader rather than the paper size: a page that takes more than a few screens of scrolling to read.

A paper converted from TeX for `./go render` is the likeliest source of long sections, so if papers get printed this way often, a converter could join `scripts/` as part of this work.

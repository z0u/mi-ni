---
status: open
tags: [figures, reports]
opened: 2026-12-01
---

# Captions as Markdown in older reports

Reports can now caption a figure in prose with a `/// caption` block, and `style-fig` prefers that to `figure_html` for anything Markdown can express. About 70 reports still caption their tables through helpers like `return figure_html(table, caption=caption, class_="report-figure")`. Each helper could return the table followed by a caption block instead. The output is the same element, so the change is only worth making when a report is edited for another reason, since each edit means a republish.

The `report-figure` class these calls pass has no rule in any stylesheet, so it can go in the same edit. The table in split-anti-seeds writes its own `<figure>` and `<figcaption>` by hand, and a caption block after the bare `<table>` would do the same job.

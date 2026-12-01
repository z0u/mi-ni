---
status: open
tags: [ci, publishing, storage]
opened: 2026-11-30
---
# Prune the print shelf

The site's PDFs live on a public bucket keyed by what they were printed from (`build_site.PrintShelf`, `prints/<key>/<name>.pdf`), and a print once written there never changes. So the shelf only grows: a prose edit adds one report's print, and a `report.css` or print-tooling change adds a fresh copy of every report (about 80 MB at the end of D2.2). Nothing reads the old ones once no deploy links them.

A sweep would keep every print that some page on the current `gh-pages` tree links (production, each preview, and each `v/<tag>/` snapshot, which never rebuilds and so keeps its prints for good), plus anything written in the last day or so, since a run in flight may have shelved a print that the branch doesn't link yet. Everything else can go. The deploy already holds the whole tree, so it could run the sweep itself as a last step, or `mini gc` could learn a second plane.

Worth doing once the bucket passes a few GB, which at a full reprint every week or two is some months away.

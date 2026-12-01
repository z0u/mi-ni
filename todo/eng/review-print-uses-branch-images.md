---
status: open
tags: [print, publishing]
opened: 2026-12-01
---
# A review print shows the deployed copy of a page's images

`./go render <page> -o x.pdf` resolves the images of a page under `docs/` to the published site, as it does the links (`scripts/render_report.py`, `local_images`). So a print made from a branch shows the image as deployed on main, not as the branch has it. The D2.2 wrap-up (PR #369) hit this: the branch marked D2.2 done in `docs/public/milestones.svg`, and the review print of the index still showed it in progress, beside a margin bar saying the line had changed.

A print for review should show the branch: bundle an image that exists on disk under `docs/` the way `local_images` already does for pages outside `docs/`, and keep resolving links (not images) to the site.

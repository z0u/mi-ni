---
status: open
tags: [mini, modal, reports]
opened: 2026-12-01
---
# A loaded `experiment.py` shadows the `src/experiment` package

The template's shared package is `src/experiment`, and every experiment directory has an `experiment.py`. Where one process loads such a script under the module name `experiment` (the e2e tests do, and `mini.lit` imports the `experiment` module beside a report, putting its directory on `sys.path`), `sys.modules["experiment"]` is then that script, and anything that resolves the package by name finds the script instead. Modal's source mount is one such lookup: `tests/mini/test_worker_source.py` saw the mount hold `/root/experiment.py` in place of the package, under pytest-xdist, when another test in the same worker had loaded a report's experiment. The test now drops the stand-in and puts `src` first on the path before it looks.

The sca2 project never hit this because its package is `src/sca`. Options: rename `src/experiment` in the template (every project renames it anyway), or load experiment scripts under a name derived from their path. Check first whether a real launch can mount the wrong module, for instance a report render followed by a Modal run in one process.

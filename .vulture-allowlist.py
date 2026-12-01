# type: ignore
# Vulture allowlist: names that are used, but in ways vulture can't see.
#
# Each entry names the file so the reason is checkable. Regenerate candidates with
# `./go check --dead` (scripts/deadcode.sh) and keep only the genuine false positives.

# Context-manager and API-shape false positives: the signatures are fixed by the
# protocol being implemented, not by what the body reads.
exc_val  # unused variable (src/mini/progress_display.py:85, 92 — __exit__/__aexit__)
exc_tb  # unused variable (src/mini/progress_display.py:85, 92 — __exit__/__aexit__)
Styler  # unused import (src/mini/temporal/dopesheet.py:13 — TYPE_CHECKING-only, used in overload return)
_.create_artists  # unused method (src/mini/vis/plt.py:184 — matplotlib HandlerBase override)
fontsize  # unused variable (src/mini/vis/plt.py:184 — create_artists' signature)

# Standard-library hooks: http.server and socketserver read these attributes and call
# these methods on the subclass.
protocol_version  # unused variable (src/mini/lit/serve.py:108 — BaseHTTPRequestHandler)
_.close_connection  # unused attribute (src/mini/lit/serve.py:163 — BaseHTTPRequestHandler)
request_queue_size  # unused variable (src/mini/lit/serve.py:176 — socketserver.TCPServer)
_.log_message  # unused method (src/mini/lit/serve.py:169, src/mini/report_print.py:154 — overridden to silence the log)
# Python-Markdown calls this on each extension it is given.
_.extendMarkdown  # unused method (src/mini/lit/notes.py:537)
# pymdownx.superfences calls a custom fence formatter with this signature.
css_class  # unused variable (src/mini/lit/page.py:49 — _mermaid_fence)
# JAX reads its compilation-cache module state; install() sets it after swapping in the shared cache.
_._cache_initialized  # unused attribute (src/mini/compile_cache.py:421)
# pypdf reads the page box on save.
_.CropBox  # unused attribute (src/mini/report_print.py:368)

# Fixtures requested for their side effect (binding an ambient store, setting the
# Modal Environment); the test body never names them.
local_store  # unused variable (tests/mini/test_apparatus.py, tests/mini/test_store_gc.py)
modal_env_dev  # unused variable (tests/mini/test_apparatus.py:613, 636)

# Pydantic metadata fields: written at construction, read only via serialization.
author  # unused variable (src/experiment/config.py)
fixes  # unused variable (src/experiment/config.py)
total_chars  # unused variable (src/experiment/config.py)
language  # unused variable (src/experiment/config.py; also src/mini/lit/page.py:49, _mermaid_fence's signature)
total_tokens  # unused variable (src/experiment/config.py)
training_tokens  # unused variable (src/experiment/training/metrics.py)
val_loss  # unused variable (src/experiment/training/metrics.py)

# Dormant infra, kept deliberately: library surface the demo reports don't
# happen to exercise.
as_df  # unused method (src/mini/temporal/dopesheet.py — public API, exercised downstream)
scale_report  # unused method (src/experiment/model/ngpt.py — nGPT diagnostic, exercised downstream)
EntropySeries  # unused class (src/subline/series.py:26)
Subline  # unused class (src/subline/subline.py:11)
lr_finder_search  # unused function (src/utils/lr_finder/lr_finder.py:18)
plot_lr_finder  # unused function (src/utils/lr_finder/vis.py:10)
group_properties_by_scale  # unused function (src/mini/temporal/vis.py:40)
Debouncer  # unused class (src/mini/_debounce.py:16 — BackgroundEmitter took over the hot path)

# The backup template's fake Hugging Face API: every name here is reached by
# `templates/backup/backup.py` through duck typing, which vulture can't follow —
# the script is loaded from a path, so there is no import edge to trace.
_.list_repo_commits  # unused method (tests/test_backup_template.py)
_.snapshot_download  # unused method (tests/test_backup_template.py)
_.list_repo_tree  # unused method (tests/test_backup_template.py)
_.bucket_info  # unused method (tests/test_backup_template.py)
raise_on_missing_files  # unused variable (tests/test_backup_template.py — download_bucket_files' signature)
ignore_patterns  # unused variable (tests/test_backup_template.py — upload_folder's signature)
# The flags a role sets to reproduce a run from before the compile cache (eng/determinism.md).
DETERMINISTIC_XLA_FLAGS  # unused variable (src/mini/compile_cache.py:34)

# Experiments may define `smoke(ctx)` beside `main(ctx)`: a small run of the same DAG,
# started by hand in place of `main` while the experiment is being built.
smoke  # unused function (docs/*/experiment.py)

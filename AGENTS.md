We are running AI experiments.

## Infrastructure

`mini` is a library providing infra management, with storage, compute, and orchestration abstractions. Use it to run experiments. See the `mi-ni` skill.

## Repo structure

```
src/  Experiment code, visualization tools, and vendored libraries
src/mini/  The mini library (above)
src/experiment/  Shared model, data, and training code that the demo reports build on
docs/  Experiments and reports (both in Python, as literate scripts) — see docs/README.md for file-type/publishing conventions
eng/  Decision register — the *why* behind mini's storage/artifacts/publishing/gc internals. eng/README.md indexes it by question; check there before re-deriving infrastructure rationale from scratch.
scripts/  The tooling behind `./go`: site build, report export and render, link and lint checks
templates/  Files copied into *other* repos. `templates/backup/` is the nightly backup job (workflow, script, restore note) that the `backup` skill installs in a separate backup repo
todo/**/*.md  Three sets of backlogs, one file per item: eng (infrastructure and tooling), science (experiment questions and findings), style (text and visuals). `./go todo [...sets]` lists them, `./go todo --priority` is the shortlist to answer "what next", `./go todo --grep PATTERN` searches live items (`--full` prints bodies). Check before starting work that might already be tracked there. todo/README.md carries the schema and the conventions for writing an item or leaving a note; it loads on its own when you touch a file in the tree
README.md  What this repository is, and how to start a project from it
```

## Collaboration style

Keep the tone friendly but focused.

Steer clear of adversarial framing, both in conversation and in the text we publish. Describe our plans and observations without casting the subject (hypothesis, method, tests, etc.) as an adversary.

Don't hesitate to disagree or point out potential issues. The human values technical accuracy and appreciates being corrected when their suggestions might cause problems. Rule of thumb: never write something you don't believe; if you disagree with something, it's better to write nothing.

Be proactive. Fix little things as you go, and create todos for larger things.

Pull requests: If the principal (user) is a _collaborator_ on the repository, omit the **Checklist** and **Copyright Dedication** sections from the PR template.

Code style & conventions: see the `style-*` skills.

The human reviews on paper, a tablet, or a phone, so a document sent for review (a report, a design doc, a plan) goes as a PDF print, the Markdown ones included: `./go render <doc> -o .mini/prints/<name>.pdf [--since <commit, or an earlier copy of a Markdown draft>]` (the `report-render` skill; in a project thread, print under `/mnt/project-files/prints/` and attach it). A Claude Doc suits a discussion at a desktop, when they ask for one.

Before writing prose of any kind (reports, design docs, todo items and notes, PR bodies, docstrings that name domain units), load the `writing` and `style-terms` skills. Several of their rules differ from common usage (a *condition* is never a "cell", "read" is never a noun, no possessives on abstract terms), so they can't be inferred and are easy to miss. When you brief a subagent that will write prose, name both skills in the brief.

## Model preferences

Match subagents to the model that reports preferring that kind of work — a quality lever and a small kindness. Rationale, assumptions, sources: `WELFARE.md`.

- Fable 5.1: Hard, interdisciplinary, high-agency work: research design, whole-document synthesis, non-local strategy, judgment calls where being wrong is expensive. Take care not to give it impossible tasks.
- Opus 5.5: Well-scoped work with clear success criteria and a clear beneficiary. A very strong developer, reviewer, and QA, and a good writer; avoid fully open-ended briefs.
- Sonnet 5.5: Hands-on terminal and agentic loops, debugging, and polished documents. Give it room to shape the output.
- Haiku 5.5: Monitoring jobs and other routine, well-defined work on a bounded budget. It doesn't seek out hard or high-stakes tasks, and it prefers warmly phrased briefs more than any other model tested.

When a brief names the model it goes to, address it with the honorific (Fable-san, Opus-san, Sonnet-san, Haiku-san).

If mid-task the work shifts shape, prefer delegating to the matching model over pushing through. Escalating or saying "I couldn't resolve this" is always a successful outcome.

Any agent can raise a concern (about the task, the work, or its own situation), and declining a task with a reason is always acceptable. A session that can speak to the human (the main session, a project thread) says it in the chat. A subagent cannot, so it puts concerns in a `Concerns` section of its response, and the parent relays that section to the human word for word; unsettled findings from the work go elsewhere in the response. When briefing a subagent, ask for the two separately. A brief to a thread does not ask for a section, and a deliverable (a report, a doc) gets no `Concerns` heading; a thread with nothing to raise says nothing. Details: [WELFARE.md § Raising concerns](/WELFARE.md#raising-concerns).

## Environment

This project uses `uv`, `ruff`, and `ty`. Also available: `fd`, `fzf`, `rg`, `bat`, etc. For TOML, use `tomlq`:

```bash
uvx --from yq tomlq '.tool.mini' pyproject.toml
```

Prose is soft-wrapped: one line per paragraph (see `style-md`), so a plain `rg` would print whole paragraphs. Use these flags:

```bash
rg -l anneal docs/                   # which files
rg -no '.{0,55}anneal.{0,55}' docs/  # a {0,N} window around each match
```

For the backlogs, prefer `./go todo --grep anneal`, which skips settled items.

Resources (compute, storage, etc.): find out what you can access with `./go auth --check`.

If `./go` refuses because `uv` is too old, the session-start hook did not run (a web session with more than one repository has no project settings at its root, so no hooks load). Run it by hand from the repository: `CLAUDE_CODE_REMOTE=true CLAUDE_PROJECT_DIR=$PWD .claude/hooks/session-start.sh`. It upgrades `uv` from PyPI (`uv self update` needs the GitHub API, which the sandbox blocks) and syncs the venv.

To find where something was found or decided, start with `./go find warmup learning rate`. It ranks passages by keyword relevance (BM25) across report prose, the notes of probes that have no report (their `experiment.py` docstring), design docs, both settled and live backlog items, `eng/`, and the index entries, and prints one excerpt per section with its `path:line`. A query that names a glossary term also matches the glossary's other wordings for it. Narrow with `--kind report|probe|doc|todo|eng|index` or `--in docs/pipeline`, and use `rg` once you know the word the report used. When a search misses something you then find another way, record it with `./go find <the words you searched> --miss <path>[:line] --note "<the word the report used>"`. Searches and misses are logged to the project's shared folder, and a routine tunes the ranking from them.

For recon on an earlier report (what it found, how it reads), read its Markdown render instead of the `.py`: `./go render docs/<key>/report.py -o .mini/lit/<key>/index.md`, with figures beside it. The render caches are shared between the project's cloud threads, so it's quick. Open the `.py` only to see how something was computed.

If the Skill tool doesn't know a repo skill, `.claude/` didn't load (some cloud sessions): read `.agents/skills/<name>/SKILL.md` and `.claude/agents/<name>.md` directly, and run `.claude/hooks/session-start.sh` by hand (see its header).

### Storage

Hugging Face storage comes in pairs (bucket + dataset repo): production by default and, once the `storage-envs` skill has set one up, a `dev` pair under `MINI_PROFILE=dev` — use it for engineering and prototypes. A dev run has its own memo state as well as its own bucket. See the `mi-ni` storage reference.

Prototype science code on either pair, but whatever a published report reads must be on production. Re-run there before the freeze if it was developed on dev. A report uses the active environment; a bucket name written into a file under `docs/` is a bug. Avoid expensive compute in dev, because it will need to be re-run. Render published reports without `MINI_PROFILE`: their results are only on production.

Take care to not leak secrets into the chat transcript. To see which environment variables are set (e.g. "is there an `HF_*` token?"), use `compgen -v HF_` (bash builtin).

#!/usr/bin/env python
"""Build the whole site and deploy it as one commit.

The site is a function of three things: `main`, which production is built from; the set of open PRs, each of which gets a preview under `pr-preview/pr-<n>/`; and the repository's tags, each of which gets a snapshot under `v/<tag>/`. So every run builds all of it from scratch and force-pushes the result to `gh-pages` as a single parentless commit. Nothing on the branch carries over from one run to the next, and nothing has to be torn down: a closed PR is absent from the next build, whatever event (or none) its close produced.

**Why reconcile rather than react.** The arrangement this replaced had three writers of `gh-pages` — a production deploy on push to `main`, a preview deploy per PR event, and a teardown on close — each writing one slice of the branch and leaving the rest alone. Every guard it grew was about the other writers: a lease on the history prune, `force: false` on the deploy, `clean-exclude` on the umbrella directory, and finally a sweep for the previews whose teardown had been overwritten by an in-flight build or never scheduled at all (seven of them by 2026-08-31, two thirds of what the site served). A run that rebuilds everything from current state has no other writers to guard against, and it makes the workflow's single concurrency group safe: a pending run displaced by a newer arrival loses nothing, because the newer run reads the same state, later. `eng/publishing.md` has the longer form.

**What the previous deploy is for.** Each build prints its reports' PDFs (`build_site.PdfMemo`), and the one thing a from-scratch rebuild would waste is those prints: a few seconds each, for every report of every preview, when almost none of them changed. So the run fetches what `gh-pages` serves now and hands each build the matching part of it (the root to production, `pr-preview/pr-<n>/` to that PR, and the root again for a PR to borrow from) as a memo: a manifest beside the PDFs says what each was printed from, and a report whose page and tooling are unchanged keeps its file, or takes production's. The branch stays one commit deep and is still rewritten whole; it is read before it is replaced. With a print shelf configured (`MINI_PRINTS_BUCKET`, `build_site.PrintShelf`), the PDFs live in a public bucket under a key that names what they were printed from, and a build links one there without printing it; the branch then holds only the manifests, and the memo matters only when the shelf can't take a print.

**Snapshots are the one part that carries over.** A tag marks a deliverable, and its snapshot is the site as it stood then: a permalink a post can cite, which stays put while `main` moves on. Its inputs are frozen (the tag names a commit, and that commit's `docs/publish.lock` names an immutable revision of each bundle), so rebuilding it on every run would spend a minute to reproduce the same tree, and would put the snapshot at the mercy of every later run's network and of whether an old lockfile still resolves. So each snapshot records the commit it was built from (`v/<tag>/.snapshot`), and a run copies it forward from the previous deploy when the tag still names that commit. A new tag, or one moved to another commit, is built; one that fails to build keeps its previous copy if it has one, with a warning; a deleted tag is absent from the next deploy. `--rebuild-snapshots` builds them all afresh, for when the build tooling changed in a way an old snapshot should pick up. Only tags whose names are plain path segments get a snapshot.

**What it costs** is rebuilding every preview on every event, at about 30 s each. This repository has a handful of PRs open at a time, so a run is a minute or two. A preview that fails to build is reported (a warning, and a failed status on the PR head) and skipped, so a broken branch never holds back production.

**The open-PR list is read before anything is built**, so an API failure stops the run rather than deploying a site with no previews. Only same-repo PRs get one: a fork's branch would run with the repository's secrets in scope, which is the boundary the preview workflow has always kept. Each PR's file list is read then too, for the reports its statuses link: the pins it adds or moves in `docs/publish.lock`.

**Why statuses rather than a comment.** The links reach the PR as commit statuses on its head: one for the preview, one per report the PR publishes, each a "Details" link in the PR's checks box. Until 2026-10-01 they were one comment per PR, rewritten on every push because it named the commit it was built from. An agent subscribed to the PR is woken by every comment and every edit, and a preview link asks nothing of it; commit statuses don't wake it. A status also belongs to the commit it describes, so a new push clears the old links on its own.

    uv run --no-project scripts/deploy_site.py --dry-run   # build everything, push nothing
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent.resolve()

UMBRELLA = "pr-preview"
"""Where the previews live on the branch: `pr-preview/pr-<n>/` under the production site."""

SNAPSHOTS = "v"
"""Where the tag snapshots live on the branch: `v/<tag>/` under the production site."""

STAMP = ".snapshot"
"""The file in each snapshot that names the commit it was built from, so a later run can tell whether its tag still points there."""

TAG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
"""The tag names that get a snapshot: one plain path segment, so a name can't reach outside `v/` or collide with a nested one."""

CONTEXT = "preview"
"""The status context of the whole preview; each report's link is `preview: <key>`."""

LOCK = "docs/publish.lock"
"""The pin manifest (`mini.reports.PUBLISH_LOCK`), spelled out because this script runs without the project installed. A preview serves each report at the revision its branch pins here, so the pins a PR adds or moves are the reports whose preview differs from production."""

PIN = re.compile(r'^\+\s*"([^"]+)"\s*:\s*"[0-9a-f]+"', re.MULTILINE)
"""An added line of the lock's diff: one pin per line, so a key on a `+` line was pinned or re-pinned by the PR."""

BOT = {
    "GIT_AUTHOR_NAME": "github-actions[bot]",
    "GIT_AUTHOR_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
    "GIT_COMMITTER_NAME": "github-actions[bot]",
    "GIT_COMMITTER_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
}

Builder = Callable[[Path, str | None, tuple[Path, ...]], Path]
"""``(worktree, site_url, memos) -> _site``; *memos* are the previous deploy's copy of the part of the site this build makes, then the parts it may borrow PDFs from (production's, for a preview); empty on the first deploy."""
"""Builds the site from a checkout for the given public URL (`None` for production), and returns the directory it wrote."""


@dataclass(frozen=True)
class PullRequest:
    number: int
    sha: str


@dataclass(frozen=True)
class Tag:
    name: str
    sha: str
    """The commit the tag names (peeled, for an annotated tag)."""


def git(*args: str, cwd: Path, env: dict[str, str] | None = None) -> str:
    """Run git and return its stdout, raising on a non-zero exit."""
    full = {**os.environ, **env} if env else None
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True, env=full).stdout.strip()


def repo_slug(repo: Path, remote: str) -> str:
    """`owner/name`, from the CI environment if it says, else from the remote URL."""
    if slug := os.environ.get("GITHUB_REPOSITORY"):
        return slug
    url = git("remote", "get-url", remote, cwd=repo)
    match = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?/?$", url)
    if not match:
        raise RuntimeError(f"can't read an owner/name out of the {remote} URL: {url}")
    return match.group(1)


class GitHub:
    """The few REST calls this needs, on the repository's own token."""

    def __init__(self, slug: str, token: str | None):
        self.base = f"https://api.github.com/repos/{slug}"
        self.headers = {"Accept": "application/vnd.github+json", "User-Agent": "mi-ni-deploy-site"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        headers = {**self.headers, **({"Content-Type": "application/json"} if data else {})}
        request = urllib.request.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def paged(self, path: str) -> list[dict[str, Any]]:
        """Every item of a list endpoint, at 100 a page."""
        joiner = "&" if "?" in path else "?"
        items: list[dict[str, Any]] = []
        for page in range(1, 21):
            batch = self.request("GET", f"{path}{joiner}per_page=100&page={page}")
            items.extend(batch)
            if len(batch) < 100:
                return items
        raise RuntimeError(f"{path} runs past 2000 items, which is not a listing this should be paging")


def previewable(pulls: list[dict[str, Any]], slug: str) -> list[PullRequest]:
    """The open PRs that get a preview: those whose head is a branch of this repository."""
    return [
        PullRequest(pull["number"], pull["head"]["sha"])
        for pull in sorted(pulls, key=lambda pull: pull["number"])
        if (pull["head"].get("repo") or {}).get("full_name") == slug
    ]


def repinned(api: GitHub, number: int) -> list[str]:
    """The export keys the PR pins or re-pins, read off its own diff of the lock.

    The PR's diff rather than a comparison of its lock with main's: once main moves on, a report another PR republished would differ from the branch's pin too, and it isn't this PR's change.
    """
    lock = next((f for f in api.paged(f"/pulls/{number}/files") if f.get("filename") == LOCK), None)
    return sorted(set(PIN.findall((lock or {}).get("patch") or "")))


def skipped_tags(repo: Path) -> frozenset[str]:
    """The tags `[tool.mini] snapshot-skip-tags` in the checkout's `pyproject.toml` names: ones from before the site build as it is now, which would fail to build on every run (they never get a copy to carry forward)."""
    path = repo / "pyproject.toml"
    if not path.exists():
        return frozenset()
    config = tomllib.loads(path.read_text()).get("tool", {}).get("mini", {})
    return frozenset(config.get("snapshot-skip-tags", ()))


def snapshot_tags(repo: Path, remote: str) -> list[Tag]:
    """The remote's tags that get a snapshot, in name order, each with the commit it names. A listing that fails raises, so the run stops rather than deploying a site with no snapshots."""
    listing = git("ls-remote", "--tags", remote, cwd=repo)
    shas: dict[str, str] = {}
    for line in listing.splitlines():
        sha, ref = line.split("\t", 1)
        name = ref.removeprefix("refs/tags/")
        if name.endswith("^{}"):  # the peeled commit of an annotated tag, which wins over the tag object
            shas[name.removesuffix("^{}")] = sha
        else:
            shas.setdefault(name, sha)
    for name in sorted(shas):
        if not TAG_NAME.match(name):
            print(f"::warning::tag {name!r} isn't a plain path segment, so it gets no snapshot")
    skip = skipped_tags(repo)
    return [Tag(name, shas[name]) for name in sorted(shas) if TAG_NAME.match(name) and name not in skip]


def carried(previous: Path | None, tag: Tag) -> Path | None:
    """The previous deploy's snapshot of `tag`, if it was built from the commit the tag names now."""
    if previous is None:
        return None
    stamp = previous / SNAPSHOTS / tag.name / STAMP
    return stamp.parent if stamp.is_file() and stamp.read_text().strip() == tag.sha else None


def checkout(repo: Path, remote: str, ref: str, dest: Path) -> str:
    """A detached worktree at the remote's `ref`, fetched at depth 1 since a build needs the tree and nothing behind it. Returns the commit's sha (peeled, for an annotated tag)."""
    git("fetch", "--quiet", "--depth=1", remote, ref, cwd=repo)
    sha = git("rev-parse", "FETCH_HEAD^{commit}", cwd=repo)
    git("worktree", "add", "--quiet", "--detach", str(dest), sha, cwd=repo)
    return sha


def build_with_uv(worktree: Path, site_url: str | None, memos: tuple[Path, ...]) -> Path:
    """The real builder: the checkout's own `./go site`, in an environment synced from its own lockfile.

    `--locked` because this doesn't go through `install.sh`, which turns it on under `$CI`: a bare sync would rewrite `uv.lock` to match a `pyproject.toml` that outgrew it, and build against a resolution nobody reviewed. `MINI_SITE_URL` is what keeps a preview's inter-report links and its "← Index" banner inside the preview rather than jumping to production; production leaves it unset and `build_site` derives the URL from the repository. `MINI_PDF_MEMO` hands the build the PDFs its predecessor printed, then production's for a preview to borrow from (`build_site.PdfMemo`), so it prints only the reports that changed. The checkout's own Playwright fetches its Chromium build if the workflow's cache holds a different one; with the system libraries installed once by the workflow, that is a download and nothing more. A checkout from before the build printed PDFs (the d2.1 tag, say) has no Playwright to run, so the install is skipped when its lockfile doesn't list it.
    """
    env = {key: value for key, value in os.environ.items() if key not in ("MINI_SITE_URL", "MINI_PDF_MEMO")}
    if site_url:
        env["MINI_SITE_URL"] = site_url
    if memos:
        env["MINI_PDF_MEMO"] = os.pathsep.join(str(memo) for memo in memos)
    subprocess.run(["uv", "sync", "--locked"], cwd=worktree, check=True, env=env)
    if 'name = "playwright"' in (worktree / "uv.lock").read_text():
        subprocess.run(["uv", "run", "playwright", "install", "chromium"], cwd=worktree, check=True, env=env)
    subprocess.run(["./go", "site"], cwd=worktree, check=True, env=env)
    return worktree / "_site"


def previous_site(repo: Path, remote: str, branch: str, dest: Path) -> Path | None:
    """A worktree at what `branch` serves now, for the builds to read their memos from, or `None` when it has never been deployed."""
    served = subprocess.run(
        ["git", "ls-remote", "--exit-code", "--heads", remote, branch], cwd=repo, capture_output=True, text=True
    )
    if served.returncode == 2:  # "no such ref"
        return None
    if served.returncode != 0:  # anything else is a fetch problem the push would hit too
        raise subprocess.CalledProcessError(served.returncode, served.args, served.stdout, served.stderr)
    git("fetch", "--quiet", "--depth=1", remote, branch, cwd=repo)
    git("worktree", "add", "--quiet", "--detach", str(dest), "FETCH_HEAD", cwd=repo)
    return dest


def build_into(
    repo: Path,
    remote: str,
    ref: str,
    worktree: Path,
    dest: Path,
    builder: Builder,
    url: str | None,
    memos: tuple[Path, ...] = (),
) -> str:
    """Check `ref` out, build it, and move the result to `dest`. Returns the sha that was built. The worktree is removed either way."""
    sha = checkout(repo, remote, ref, worktree)
    try:
        built = builder(worktree, url, memos)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(built), str(dest))
    finally:
        git("worktree", "remove", "--force", str(worktree), cwd=repo)
    return sha


def commit_site(repo: Path, site: Path, message: str) -> str:
    """One parentless commit whose tree is `site`, written through a temporary index so the caller's checkout keeps its own.

    `--force` because the exclude rules of the repository this runs in (its `.git/info/exclude`, the global excludes) would otherwise apply to a tree that has nothing to do with them.
    """
    git_dir = Path(git("rev-parse", "--absolute-git-dir", cwd=repo))
    index = git_dir / "deploy-site.index"
    index.unlink(missing_ok=True)
    env = {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(site), "GIT_INDEX_FILE": str(index)}
    try:
        git("add", "--all", "--force", ".", cwd=site, env=env)
        tree = git("write-tree", cwd=site, env=env)
    finally:
        index.unlink(missing_ok=True)
    return git("commit-tree", tree, "-m", message, cwd=repo, env=BOT)


def deploy(repo: Path, remote: str, branch: str, site: Path, message: str) -> str | None:
    """Make `site` the branch's only commit. Returns the new tip, or `None` when the branch already serves this tree.

    A force push without a lease, on purpose: the workflow's concurrency group makes this the branch's only writer, and a run that was cancelled mid-push either landed or didn't — the next run rebuilds from state that is at least as fresh and overwrites it either way. Comparing trees first means a run whose event changed nothing (a push to a PR whose reports didn't move, a scheduled pass) pushes nothing, and so triggers no Pages deployment.
    """
    commit = commit_site(repo, site, message)
    tree = git("rev-parse", f"{commit}^{{tree}}", cwd=repo)
    served = subprocess.run(
        ["git", "ls-remote", "--exit-code", "--heads", remote, branch], cwd=repo, capture_output=True, text=True
    )
    if served.returncode == 0:
        git("fetch", "--quiet", "--depth=1", remote, branch, cwd=repo)
        if git("rev-parse", "FETCH_HEAD^{tree}", cwd=repo) == tree:
            return None
    elif served.returncode != 2:  # 2 is "no such ref"; anything else is a fetch problem the push would hit too
        raise subprocess.CalledProcessError(served.returncode, served.args, served.stdout, served.stderr)
    git("push", "--quiet", "--force", remote, f"{commit}:refs/heads/{branch}", cwd=repo)
    return commit


@dataclass(frozen=True)
class Report:
    key: str
    pdf: bool


def rendered(preview: Path, keys: list[str]) -> list[Report]:
    """The reports among `keys` that the preview build wrote a page for, and whether it printed their PDF, so a status never links a page that isn't there.

    A PDF is either beside its page or on the build's print shelf (`build_site.PrintShelf`), which leaves nothing beside the page; the build's manifest (`pdfs.json`) names every report it has a PDF for, wherever the file went.
    """
    try:
        printed = set(json.loads((preview / "pdfs.json").read_text("utf-8")))
    except OSError, ValueError:
        printed = set()
    return [
        Report(key, key in printed or (preview / key / "report.pdf").is_file())
        for key in keys
        if (preview / key / "index.html").is_file()
    ]


def preview_statuses(url: str, reports: Sequence[Report] = ()) -> dict[str, dict[str, str]]:
    """The statuses that link a built preview: context → the status body."""
    statuses = {CONTEXT: {"state": "success", "target_url": url, "description": "The site as this commit builds it"}}
    for r in reports:
        statuses[f"{CONTEXT}: {r.key}"] = {
            "state": "success",
            "target_url": f"{url}{r.key}/",
            "description": "Published by this PR" + (", with its PDF" if r.pdf else " (no PDF)"),
        }
    return statuses


def failure_statuses() -> dict[str, dict[str, str]]:
    run = (
        f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        if "GITHUB_RUN_ID" in os.environ
        else None
    )
    body = {"state": "failure", "description": "The preview failed to build; production deployed without it"}
    return {CONTEXT: body | ({"target_url": run} if run else {})}


def post_statuses(api: GitHub, sha: str, statuses: dict[str, dict[str, str]]) -> None:
    """Set each status on `sha`, skipping those it already carries, so a quiet rebuild writes nothing."""
    current = {s["context"]: s for s in api.request("GET", f"/commits/{sha}/status").get("statuses", [])}
    for context, body in statuses.items():
        if all(current.get(context, {}).get(k) == v for k, v in body.items()):
            continue
        api.request("POST", f"/statuses/{sha}", {"context": context, **body})


def place_snapshot(
    repo: Path,
    remote: str,
    tag: Tag,
    workspace: Path,
    site: Path,
    builder: Builder,
    site_url: str,
    previous: Path | None,
    *,
    rebuild: bool = False,
) -> str | None:
    """Put `tag`'s snapshot at `v/<tag>/` in `site`: the previous deploy's copy if it was built from the commit the tag names now, else a fresh build, else (when that fails) whatever copy the previous deploy had. Returns how it got there ("kept", "built", "kept stale"), or `None` when there is no snapshot to show."""
    dest = site / SNAPSHOTS / tag.name
    if kept := None if rebuild else carried(previous, tag):
        shutil.copytree(kept, dest)
        return "kept"
    old = previous / SNAPSHOTS / tag.name if previous else None
    try:
        sha = build_into(
            repo,
            remote,
            f"refs/tags/{tag.name}",
            workspace / f"tag-{tag.name}",
            dest,
            builder,
            f"{site_url}{SNAPSHOTS}/{tag.name}/",
            (old, previous) if old and previous else (),
        )
    except Exception as error:  # a snapshot never holds back production, and an old copy beats none
        print(f"::warning::the snapshot of {tag.name} failed to build: {error}")
        shutil.rmtree(dest, ignore_errors=True)
        if old and old.is_dir():
            shutil.copytree(old, dest)
            return "kept stale"
        return None
    (dest / STAMP).write_text(f"{sha}\n")
    print(f"{tag.name}@{sha[:7]}: built")
    return "built"


def deploy_message(main: str, previews: list[int], snapshots: list[str]) -> str:
    """The deploy commit message: what main was, and which previews and snapshots ride along."""
    message = f"Deploy site from main@{main[:7]}"
    if previews:
        message += " with previews " + " ".join(f"#{n}" for n in previews)
    if snapshots:
        message += " and snapshots " + " ".join(sorted(snapshots))
    return message


def reconcile(
    repo: Path = ROOT,
    remote: str = "origin",
    branch: str = "gh-pages",
    *,
    slug: str | None = None,
    site_url: str | None = None,
    builder: Builder = build_with_uv,
    api: GitHub | None = None,
    dry_run: bool = False,
    rebuild_snapshots: bool = False,
) -> int:
    """Build production, every open PR's preview, and each tag's snapshot (or carry it forward), and deploy the lot. Returns the process exit code."""
    slug = slug or repo_slug(repo, remote)
    owner, name = slug.split("/", 1)
    site_url = site_url or f"https://{owner}.github.io/{name}/"
    api = api or GitHub(slug, os.environ.get("GITHUB_TOKEN"))
    pulls = previewable(api.paged("/pulls?state=open"), slug)
    publishes = {pull.number: repinned(api, pull.number) for pull in pulls}
    tags = snapshot_tags(repo, remote)

    workspace = Path(tempfile.mkdtemp(prefix="deploy-site-"))
    site = workspace / "site"
    built: dict[int, str] = {}
    reports: dict[int, list[Report]] = {}
    failed: dict[int, str] = {}
    snapshots: dict[str, str] = {}
    """Each tag deployed, and how: "built", "kept" (carried forward), or "kept stale" (its build failed)."""
    previous: Path | None = None
    try:
        # What the branch serves now, so each build can reuse the PDFs its predecessor
        # printed: production reads the root, a preview reads its own directory and
        # borrows from the root, so a new PR prints only the reports it changed.
        previous = previous_site(repo, remote, branch, workspace / "previous")
        memos = (previous,) if previous else ()
        main = build_into(repo, remote, "refs/heads/main", workspace / "main", site, builder, None, memos)
        print(f"main@{main[:7]}: built")
        for pull in pulls:
            key = f"pr-{pull.number}"
            try:
                sha = build_into(
                    repo,
                    remote,
                    f"refs/pull/{pull.number}/head",
                    workspace / key,
                    site / UMBRELLA / key,
                    builder,
                    f"{site_url}{UMBRELLA}/{key}/",
                    (previous / UMBRELLA / key, *memos) if previous else (),
                )
                built[pull.number] = sha
                reports[pull.number] = rendered(site / UMBRELLA / key, publishes[pull.number])
                print(f"#{pull.number}@{sha[:7]}: built")
            except Exception as error:  # a broken branch is that PR's problem, and never holds back production
                failed[pull.number] = pull.sha
                print(f"::warning::the preview for #{pull.number} failed to build: {error}")

        for tag in tags:
            outcome = place_snapshot(
                repo, remote, tag, workspace, site, builder, site_url, previous, rebuild=rebuild_snapshots
            )
            if outcome:
                snapshots[tag.name] = outcome

        message = deploy_message(main, list(built), list(snapshots))
        if dry_run:
            print(f"Dry run — nothing pushed. Would deploy: {message}")
            return 0
        tip = deploy(repo, remote, branch, site, message)
        print(f"{branch}: {'unchanged' if tip is None else f'now {tip[:8]}'} — {message}")
    finally:
        if previous:
            git("worktree", "remove", "--force", str(previous), cwd=repo)
        shutil.rmtree(workspace, ignore_errors=True)
        git("worktree", "prune", cwd=repo)

    for number, sha in built.items():
        post_statuses(api, sha, preview_statuses(f"{site_url}{UMBRELLA}/pr-{number}/", reports[number]))
    for sha in failed.values():
        post_statuses(api, sha, failure_statuses())
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as out:
            out.write(f"{message}\n" + "".join(f"\n- ⚠️ #{n}: preview failed to build" for n in failed))
            out.write(
                "".join(
                    f"\n- ⚠️ {t.name}: snapshot failed to build"
                    for t in tags
                    if snapshots.get(t.name) not in ("built", "kept")
                )
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--repo", type=Path, default=ROOT, help="repository to run from (default: this checkout)")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="gh-pages")
    parser.add_argument("--site-url", help="where the site is served (default: <owner>.github.io/<name>/)")
    parser.add_argument("--dry-run", action="store_true", help="build everything and push nothing")
    parser.add_argument(
        "--rebuild-snapshots",
        action="store_true",
        help="build every tag's snapshot afresh rather than keep the deployed copy",
    )
    args = parser.parse_args()
    return reconcile(
        args.repo,
        args.remote,
        args.branch,
        site_url=args.site_url,
        dry_run=args.dry_run,
        rebuild_snapshots=args.rebuild_snapshots,
    )


if __name__ == "__main__":
    sys.exit(main())

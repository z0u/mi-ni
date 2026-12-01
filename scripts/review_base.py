#!/usr/bin/env python
"""Export reports as they were at a git ref, as the baseline a re-review print is marked against (``./go render <report> -o <name>.pdf --since <ref>``).

A reader reviews a report on paper, rounds apart, and from the second round on wants to see what changed since the version they last annotated. The site build marks that in the print's margin (:mod:`mini.review_marks`), comparing the report's page with the page as it was at *ref*. This script makes the second one: it checks *ref* out in a throwaway worktree and runs that checkout's own exporter over each named report, so the baseline is woven by the code the reader saw it woven by. The current environment runs it, with the checkout's ``src/`` first on the path, which is fine for the recent refs this is for; a ref old enough to need other dependencies fails, and says so.

The export is of the results the store holds now: a report reads its results through refs that a re-run overwrites, so after a re-run the baseline's numbers are today's and a line whose number changed with it gets no bar. The reader's marks are about the prose, so this is accepted. The checkout shares this project's ``.mini/store``, its cache, and the weave cache (symlinks), so nothing is downloaded or woven twice.

A baseline lands at ``.mini/review/<sha>/<key>/`` and is kept, so the next print against the same ref reuses it (nothing prunes them; ``rm -r .mini/review`` when they pile up). A report that did not exist at *ref* has none, and its print carries no marks.

A Markdown draft with no commit to name can be marked against an earlier copy of itself instead (``--since FILE``, :func:`export_file`).
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from mini.reports import export_dir, export_key
from mini.review_marks import baseline_dir

ROOT = Path(__file__).parent.parent.resolve()
REVIEW = ROOT / ".mini" / "review"


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def resolve(ref: str) -> str:
    """The full commit id of *ref*."""
    try:
        return git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    except subprocess.CalledProcessError:
        sys.exit(f"review_base: unknown git ref {ref!r}")


def export_at(sha: str, reports: list[Path]) -> None:
    """Export each of *reports* as it was at *sha*, into :func:`baseline_dir`; those already there are skipped."""
    todo = []
    for report in reports:
        rel = report.resolve().relative_to(ROOT).as_posix()
        if (baseline_dir(sha, export_key(report)) / "index.html").is_file():
            print(f"  baseline {rel} @ {sha[:7]}: already exported")
        elif subprocess.run(["git", "cat-file", "-e", f"{sha}:{rel}"], cwd=ROOT, capture_output=True).returncode:
            print(f"  baseline {rel} @ {sha[:7]}: not in that commit, so its print is unmarked")
        else:
            todo.append(rel)
    if not todo:
        return
    checkout = REVIEW / "checkouts" / sha
    shutil.rmtree(checkout, ignore_errors=True)
    git("worktree", "prune")
    git("worktree", "add", "--detach", str(checkout), sha)
    try:
        # The checkout's own .mini/ is empty, so point its stores at ours: the results are there (a
        # local store) or warm there (the bucket's cache), and the weave cache spares the cells.
        (checkout / ".mini").mkdir(exist_ok=True)
        for name in ("store", "store-cache", "lit-cache"):
            (ROOT / ".mini" / name).mkdir(parents=True, exist_ok=True)
            (checkout / ".mini" / name).symlink_to(ROOT / ".mini" / name, target_is_directory=True)
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join(filter(None, [str(checkout / "src"), os.environ.get("PYTHONPATH")]))
        }
        cmd = [sys.executable, "scripts/export_reports.py", *todo]
        print(f"  baseline @ {sha[:7]}: exporting {len(todo)} report(s) from a checkout of that commit")
        if subprocess.run(cmd, cwd=checkout, env=env).returncode:
            sys.exit(
                f"review_base: exporting at {sha[:7]} failed (see above); a ref that old may need its own environment"
            )
        for rel in todo:
            # The checkout's exporter writes under the checkout's own .mini/.
            src = checkout / export_dir(ROOT / rel).relative_to(ROOT)
            dest = baseline_dir(sha, export_key(ROOT / rel))
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(src, dest)
            print(f"  baseline {rel} @ {sha[:7]} -> {dest.relative_to(ROOT)}")
    finally:
        git("worktree", "remove", "--force", str(checkout))


def render_md_at(sha: str, page: Path) -> None:
    """Weave Markdown *page* as it was at *sha* into :func:`baseline_dir`, unless it is already there.

    A Markdown page has no cells and reads no results, so there is nothing for a checkout to run: its old text goes through today's weave (:mod:`mini.lit`), and the two pages differ only where the text does.
    """
    rel = page.resolve().relative_to(ROOT).as_posix()
    dest = baseline_dir(sha, export_key(page))
    if (dest / "index.html").is_file():
        print(f"  baseline {rel} @ {sha[:7]}: already rendered")
        return
    try:
        text = git("show", f"{sha}:{rel}")
    except subprocess.CalledProcessError:
        print(f"  baseline {rel} @ {sha[:7]}: not in that commit, so its print is unmarked")
        return
    _weave_md(page, text, dest)
    print(f"  baseline {rel} @ {sha[:7]} -> {dest.relative_to(ROOT)}")


def _weave_md(page: Path, text: str, dest: Path) -> None:
    """Weave *text* as Markdown page *page* through today's code, into ``dest/index.html``."""
    from mini.lit.document import Runner, parse
    from mini.lit.render import compose

    html, _ = compose(Runner(page).weave(parse(page, text)))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.html").write_text(html, "utf-8")


def file_slot(earlier: Path) -> str:
    """The name a baseline made from file *earlier* is kept under, where a commit id would name one made from a ref: a digest of the file, so two prints against the same earlier version share a directory."""
    return "file-" + hashlib.sha256(earlier.read_bytes()).hexdigest()[:16]


def export_file(earlier: Path, page: Path) -> Path:
    """Weave *earlier*, an earlier copy of Markdown *page*, into :func:`baseline_dir` as the baseline its print is marked against, and return the directory.

    For a draft with no commit to name: an agent keeps numbered copies (``draft-1.md``, ``draft-2.md``) and prints the second ``--since`` the first. The copy is woven by today's code as if it were *page*, so the two pages differ only where the text does. It is woven afresh each time (no reuse, unlike a ref's baseline), since a file can change under the same name. Its images are not bundled here; the caller does that, as it does for the current page.

    A literate report has no such option. It lives in the repo and is edited in place, so the round last reviewed is a commit (``HEAD`` for uncommitted edits), and its baseline is an export from a checkout of that commit (:func:`export_at`).
    """
    dest = baseline_dir(file_slot(earlier), export_key(page))
    shutil.rmtree(dest, ignore_errors=True)
    _weave_md(page, earlier.read_text("utf-8"), dest)
    print(f"  baseline {earlier} -> {dest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", help="the commit the reader last reviewed (any git ref)")
    ap.add_argument("reports", nargs="+", type=Path, help="report scripts, e.g. docs/pipeline/report.py")
    args = ap.parse_args()
    export_at(resolve(args.ref), args.reports)


if __name__ == "__main__":
    main()

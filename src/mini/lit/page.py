"""
Markdown to HTML, and the page around it.

The Markdown dialect is python-markdown with the pymdownx extensions (tables, footnotes, ``///`` admonitions, details, captions and HTML elements, arithmatex math, superfences, highlight, tilde/caret/mark, attribute lists), the dialect the reports are written in. A figure is an image (or a table, or any block) followed by a ``/// caption`` block, which wraps it in a ``<figure>`` with the caption in a ``<figcaption>``: the same element ``mini.vis.figure_html`` builds from Python. Captioned figures inside a ``//// html | figure`` block (the longer fence sets it apart from the captions inside), with a caption after it, are sub-figures under that caption. The page is one HTML file: our stylesheets inline (``base.css``, shared with the site's Markdown pages, then ``lit.css``, the frame, then the Pygments styles), the body in ``<main class="lit">``, and KaTeX pulled from a CDN only when the document has math.
"""

from __future__ import annotations

import html
import re
from functools import cache
from pathlib import Path
from typing import Any

import markdown
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from pygments.formatters.html import HtmlFormatter
from pymdownx.slugs import slugify

from mini.lit.notes import NotesExtension, Term

__all__ = ["to_html", "page", "render_fragment", "expand_toc"]

BASE_CSS_PATH = Path(__file__).with_name("base.css")  # shared with the site's Markdown pages
CSS_PATH = Path(__file__).with_name("lit.css")  # the frame; its header maps the rest of the CSS

EXTENSIONS = [
    "tables",
    "def_list",
    "footnotes",
    "attr_list",
    "md_in_html",
    "sane_lists",
    "toc",
    "pymdownx.arithmatex",
    "pymdownx.superfences",
    "pymdownx.highlight",
    "pymdownx.inlinehilite",
    "pymdownx.tilde",
    "pymdownx.caret",
    "pymdownx.mark",
    "pymdownx.tasklist",
    "pymdownx.blocks.admonition",
    "pymdownx.blocks.details",
    "pymdownx.blocks.caption",
    "pymdownx.blocks.html",  # `/// html | figure` groups captioned figures as sub-figures
    "pymdownx.magiclink",
]


def _mermaid_fence(source: str, language: str, css_class: str, options: Any, md: Any, **kwargs: Any) -> str:
    """A ```mermaid fence as the ``<pre class="mermaid">`` the library renders into; until its script runs, the page shows the diagram source."""
    return f'<pre class="mermaid">{html.escape(source)}</pre>'


EXTENSION_CONFIGS = {
    "pymdownx.arithmatex": {"generic": True, "smart_dollar": False},
    "pymdownx.superfences": {"custom_fences": [{"name": "mermaid", "class": "mermaid", "format": _mermaid_fence}]},
    "pymdownx.highlight": {"css_class": "highlight", "guess_lang": False},
    "footnotes": {"BACKLINK_TITLE": "Back to text"},
    "toc": {
        "permalink": True,
        "permalink_class": "anchor-link",
        "permalink_title": "Link to this heading",
        "slugify": slugify(case="lower"),
    },
}


class _FigureImages(Treeprocessor):
    """Lift a lone image out of its paragraph when the paragraph is the body of a figure.

    Markdown puts an image in a ``<p>``, so a captioned one arrives as ``<figure><p><img></p><figcaption>``. The paragraph margins would pad the image away from its caption, and a figure from Python (``mini.vis.figure_html``) holds its ``<img>`` bare, so this makes the two the same element.
    """

    def run(self, root: Any) -> None:
        for fig in root.iter("figure"):
            for i, child in enumerate(list(fig)):
                if child.tag != "p" or (child.text or "").strip() or len(child) != 1:
                    continue
                img = child[0]
                if img.tag != "img" or (img.tail or "").strip():
                    continue
                img.tail = child.tail
                fig.remove(child)
                fig.insert(i, img)


class _FiguresExtension(Extension):
    def extendMarkdown(self, md: markdown.Markdown) -> None:  # noqa: N802 (the Markdown API's name)
        md.treeprocessors.register(_FigureImages(md), "lit-figure-images", 5)


def _converter(notes: NotesExtension | None = None) -> markdown.Markdown:
    return markdown.Markdown(
        extensions=[*EXTENSIONS, _FiguresExtension(), *([notes] if notes else [])], extension_configs=EXTENSION_CONFIGS
    )


# A pending mark (``mini.lit.document._Pending``) is HTML, which a code span or fence would
# show as text, and a highlighted fence would tokenise. So it crosses the converter as one
# plain word (hex keeps it alphanumeric, which every lexer keeps whole) and is a mark again
# in the output, wherever it landed.
_MARK_RE = re.compile(r'<mark class="pending">(.*?)</mark>')
_MARK_WORD_RE = re.compile(r"litpending([0-9a-f]+)z")


def _hide_marks(text: str) -> str:
    return _MARK_RE.sub(lambda m: f"litpending{m[1].encode().hex()}z", text)


def _show_marks(fragment: str) -> str:
    return _MARK_WORD_RE.sub(lambda m: f'<mark class="pending">{bytes.fromhex(m[1]).decode()}</mark>', fragment)


# A table of contents in a Markdown page: `<!-- toc -->` on its own line. GitHub hides the
# comment (it has an outline of its own), and Python-Markdown passes it through, so the
# renderer can swap it for a list of the headings.
TOC_MARKER_RE = re.compile(r"<!--\s*toc\s*-->")
TOC_LEVELS = (2, 3)


def _toc_entries(tokens: list[dict]) -> list[dict]:
    """The headings at the ToC levels, in page order, flattened out of the converter's nesting."""
    return [entry for t in tokens for entry in ([t] if t["level"] in TOC_LEVELS else []) + _toc_entries(t["children"])]


def _toc_list(tokens: list[dict]) -> str:
    """A list of the h2 headings, each with its h3 headings nested under it."""
    groups: list[tuple[dict | None, list[dict]]] = []
    for t in _toc_entries(tokens):
        if t["level"] == TOC_LEVELS[0] or not groups:
            groups.append((t, []) if t["level"] == TOC_LEVELS[0] else (None, [t]))
        else:
            groups[-1][1].append(t)

    def link(t: dict) -> str:
        return f'<a href="#{t["id"]}">{t["html"]}</a>'

    items = []
    for head, subs in groups:
        sub = f"<ul>{''.join(f'<li>{link(s)}</li>' for s in subs)}</ul>" if subs else ""
        items.append(f"<li>{link(head) if head else ''}{sub}</li>")
    return f"<ul>{''.join(items)}</ul>"


def expand_toc(fragment: str, toc_tokens: list[dict]) -> str:
    """Swap a ``<!-- toc -->`` marker for a nested list of the h2 and h3 headings, from a converter's ``toc_tokens``."""
    if not TOC_MARKER_RE.search(fragment):
        return fragment
    toc = f'<nav class="toc">{_toc_list(toc_tokens)}</nav>'
    return TOC_MARKER_RE.sub(lambda _: toc, fragment, count=1)


def to_html(text: str, *, notes: bool = True, glossary: dict[str, Term] | None = None) -> str:
    """Render a Markdown document to an HTML fragment (a fresh converter per call, so footnote numbering starts at 1).

    With *notes*, footnotes are also placed beside the text that cites them, and the first use per section of each term in the document's own glossary or the shared *glossary* carries its definition (:mod:`mini.lit.notes`).
    """
    md = _converter(NotesExtension(glossary) if notes else None)
    return _show_marks(expand_toc(md.convert(_hide_marks(text)), md.toc_tokens))  # ty: ignore[unresolved-attribute]


def render_fragment(text: str) -> str:
    """Render a short piece of Markdown (a caption) to HTML, with the same dialect as the document body and no notes."""
    return to_html(text, notes=False)


@cache
def stylesheet() -> str:
    light = HtmlFormatter(style="default").get_style_defs(".highlight")
    dark = HtmlFormatter(style="github-dark").get_style_defs(".highlight")
    return f"{BASE_CSS_PATH.read_text()}\n{CSS_PATH.read_text()}\n{light}\n@media (prefers-color-scheme: dark) {{\n{dark}\n}}\n"


_KATEX = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {delimiters: [{left: '\\\\(', right: '\\\\)', display: false}, {left: '\\\\[', right: '\\\\]', display: true}]})"></script>
"""

# Mermaid, pinned so a diagram renders the same on every build. Loaded only by a page that
# holds a diagram, since the bundle is a few MB. It picks up the reader's colour scheme the
# way the stylesheet does (a scheme changed after load lands on the next reload), and a
# print, which asks for the light scheme before the page loads, gets the light theme.
# Labels are SVG text: an HTML label is sized under the screen styles, and the print
# styles' larger line height then clips it.
MERMAID_VERSION = "11.12.3"
MERMAID_URL = f"https://cdn.jsdelivr.net/npm/mermaid@{MERMAID_VERSION}/dist/mermaid.esm.min.mjs"
_MERMAID = f"""<script type="module">
import mermaid from "{MERMAID_URL}";
const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
mermaid.initialize({{ startOnLoad: false, theme: dark ? "dark" : "default", htmlLabels: false, flowchart: {{ htmlLabels: false }} }});
await mermaid.run();
</script>
"""

# One <link> shared with the site's Markdown pages (scripts/build_site.py), so every page loads the same faces from the same place.
FONTS = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lora:wght@400..700&family=PT+Sans:wght@400;700&family=Fira+Mono:wght@400;500;700&display=swap">'


# The content column. What the print waits for, and what tells a page rendered by this
# module from one an earlier exporter wrote (:func:`is_lit_page`).
MAIN_OPEN = '<main class="lit">'


def is_lit_page(html: str) -> bool:
    """Whether *html* is a page this module rendered, rather than an export from before ``mini.lit``."""
    return MAIN_OPEN in html


def page(body_html: str, *, title: str, extra_head: str = "", extra_body: str = "") -> str:
    """Wrap a rendered body in a complete, self-styled HTML page."""
    scripts = (_KATEX if 'class="arithmatex"' in body_html else "") + (
        _MERMAID if '<pre class="mermaid">' in body_html else ""
    )
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"{FONTS}\n<style>\n{stylesheet()}</style>\n{scripts}{extra_head}</head>\n"
        f"<body>\n{MAIN_OPEN}\n{body_html}\n</main>\n{extra_body}</body>\n</html>\n"
    )


_TITLE_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL)

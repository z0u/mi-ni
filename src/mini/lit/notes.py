"""
Sidenotes and glossary notes: what a footnote or a defined term says, placed next to the text that needs it.

A python-markdown extension (:class:`NotesExtension`) that rewrites the converted tree, so the Markdown stays plain and the woven ``index.md`` is unchanged. Two things become notes:

- **Footnotes.** Each footnote reference gets a copy of its footnote's text right after it, as a ``<span class="sidenote">``. The list at the end of the document stays, with each item that has a sidenote marked ``sidenoted`` and its number pinned (``value``), so the stylesheet can hide it where the sidenote shows and the remaining items keep their numbers.
- **Defined terms.** The first use of a defined term in each ``h2`` section is wrapped in a ``<dfn class="term">`` and followed by the definition, as a ``<span class="sidenote glossnote">``. Definitions come from the definition lists in the document itself (:func:`local_terms`: a ``## Glossary``, and equally a ``## Measurements`` or a ``## References`` naming other experiments), which win, and then from a shared dictionary (:func:`load_glossary`, ``docs/glossary.md``); see :func:`dl_terms` for the syntax. A term is matched case-insensitively as a whole word, with a plural ``s``/``es``, in running prose and link text: not in code, headings, tables, captions, math, or the definition lists themselves. In a link, the ``dfn`` wraps the term's words inside the link, and the note follows the link rather than sitting inside it (a term inside the link's own markup, such as code, makes the whole link the ``dfn``). ``[text](term:key)`` marks a use the matcher would miss (other wording, or a term the dictionary keeps off auto-matching).
- **Cited works.** A term whose name is a link (:attr:`Term.work`: another experiment, from a ``## References`` list) is the title of a work, so each use of it is a ``<cite>``, its first use in a section (inside the ``dfn``) and every later one, which has no note. In a link, the ``cite`` holds the name alone (``<a>the <cite>recipe-compare</cite> experiment</a>``), unless the link text has markup of its own.

Each marked term ends in a ring, ``<span class="term-ring">``, which the stylesheet draws as a small raised circle. The ring sits in a ``term-end`` span with the term's last word, and a stop right after the note (``removal.``) goes in a ``term-keep`` span with the term and its note, so that a line never starts with the ring or the stop.

Where a note goes is the stylesheet's call (``lit.css``): in the margin on a wide screen and on paper, and on hover or focus of its marker on a narrow screen. A note whose marker sits where a margin float cannot reach (a table cell, a caption, a heading) is marked ``popover`` and only ever shows on hover; its footnote keeps its place in the list, so paper still has it. The floats stack rather than overlap because each one clears the one before it (``clear: right``).

A footnote with block content other than paragraphs (a list, a code block) is left to the list: a note is inline markup, since it sits inside the paragraph that cites it.

Each note leads with a *gloss*, a few words to jog the reader's memory, marked ``<span class="gloss">``; the rest of it follows in one ``<span class="more">`` (a footnote's later paragraphs are ``sidenote-p`` spans in it), so it can open as one box. The stylesheets show the gloss alone in the margin until the note or its marker is hovered or focused, and on paper. The gloss is the first sentence of the note, or what comes before a colon if that is shorter (:func:`_lead_end`), so a note that leads with a short sentence or a "head: explanation" needs nothing more.
"""

from __future__ import annotations

import copy
import html
import re
import xml.etree.ElementTree as etree
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import markdown
import markdown.util
from markdown.extensions import Extension
from markdown.extensions.footnotes import NBSP_PLACEHOLDER
from markdown.preprocessors import Preprocessor
from markdown.treeprocessors import Treeprocessor

__all__ = ["Term", "NotesExtension", "dl_terms", "load_glossary", "local_terms"]


@dataclass(frozen=True)
class Term:
    """A defined term: its display name, its definition as an HTML fragment (inline), the words that match it, whether prose is scanned for it, and its name as written when that has markup (a link, code)."""

    name: str
    definition: str
    aliases: tuple[str, ...] = ()
    auto: bool = True
    label: str = ""

    def parts(self) -> tuple[str, str]:
        """The note as a gloss and the rest (empty when the gloss is all of it)."""
        return _split_html(self.definition)

    @property
    def work(self) -> bool:
        """Whether the term names another document: its name is written as a link."""
        return self.label.startswith("<a ")

    @property
    def key(self) -> str:
        return _norm(self.name)

    @property
    def forms(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


# The inline dialect of the page (mini.lit.page), so a definition's math and marks render as they would in the text.
_DL_MD = markdown.Markdown(
    extensions=["def_list", "attr_list", "pymdownx.arithmatex", "pymdownx.tilde", "pymdownx.caret", "pymdownx.mark"],
    extension_configs={"pymdownx.arithmatex": {"generic": True, "smart_dollar": False}},
)
_DL_ITEM_RE = re.compile(r"<(dt|dd)\b([^>]*)>(.*?)</\1>", re.DOTALL)
_BLOCK_TAG_RE = re.compile(r"<(?:p|ul|ol|table|pre|div|dl|blockquote|figure)\b", re.IGNORECASE)


def dl_terms(markdown_text: str) -> dict[str, Term]:
    """The terms that the definition lists in *markdown_text* define, in Markdown syntax or as a raw ``<dl>``.

    Each definition (``<dd>``) belongs to the terms (``<dt>``) above it: the first is the name, and any others are aliases. A name is matched whole, so ``Selection rule (frozen)`` is never a use of "frozen", and ``Anchored, fixed labels`` never one of "anchored". Other wordings that should not show in the list go in a ``data-forms`` attribute, split on semicolons (``ᾱ (containment) {data-forms="ᾱ; containment"}``, or ``<dt data-forms="…">``). A term with the class ``manual`` (``Band {.manual}``) is only marked where written as ``[text](term:band)``, which suits a term that is also an everyday word. A term written with markup keeps it in its note, so a linked name (``[gpt-sweep](/docs/gpt-sweep/report.py)``) links from the margin too. A definition with block content other than paragraphs is skipped, since a note is inline markup::

        Expected exact match
        EEM
        :   The task score, as the chance that a drawn answer agrees with a true one. …
    """
    terms: dict[str, Term] = {}
    dts: list[tuple[str, str]] = []
    after_dd = False
    for tag, attrs, body in _DL_ITEM_RE.findall(_DL_MD.reset().convert(markdown_text)):
        if tag == "dt":
            if after_dd:
                dts.clear()
                after_dd = False
            dts.append((attrs, body.strip()))
            continue
        after_dd = True
        definition = _unwrap_p(body.strip())
        if not dts or _BLOCK_TAG_RE.search(definition):
            continue
        (attrs, label), *others = dts
        name = _plain(label)
        # The whole entry is the name: "Selection rule (frozen)" is not a use of "frozen".
        forms = re.search(r'\bdata-forms="([^"]*)"', attrs)
        also = [f.strip() for f in html.unescape(forms[1]).split(";")] if forms else []
        aliases = (*(f for f in also if f), *(_plain(n) for _, n in others))
        auto = not re.search(r'class="[^"]*\bmanual\b', attrs)
        t = Term(name, definition, aliases, auto, label if "<" in label else "")
        terms.setdefault(t.key, t)
    return terms


def _plain(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def load_glossary(path: Path) -> dict[str, Term]:
    """The shared dictionary at *path*: the definition lists in a Markdown file (:func:`dl_terms`), or nothing when there is no file."""
    return dl_terms(path.read_text("utf-8")) if path.is_file() else {}


_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[`~]*[ \t]*$", re.MULTILINE | re.DOTALL)


def local_terms(text: str) -> dict[str, Term]:
    """The terms that the definition lists anywhere in a document define (:func:`dl_terms`), outside fenced code; the first definition of a term wins."""
    return dl_terms(_FENCE_RE.sub("", text))


def _unwrap_p(fragment: str) -> str:
    """Drop one wrapping ``<p>``, and join several paragraphs with a line break: a note is inline markup."""
    s = fragment.strip()
    paras = re.findall(r"<p>(.*?)</p>", s, re.DOTALL)
    if paras and re.sub(r"<p>.*?</p>", "", s, flags=re.DOTALL).strip() == "":
        return "<br>".join(p.strip() for p in paras)
    return s


# A sentence ends at a stop (and any closing quote or bracket) and a space, before a capital,
# a symbol (σ, $, a quote), the end of the text, or the element that follows it. A lead can
# also end at a colon, as in "Exponential moving average: a running average that …".
_COLON_RE = re.compile(r"(?:^|(?<=\S)):\s")
_STOP_RE = re.compile(r"[.!?][\"')\]\u201d\u2019]*(\s+)")
_ABBREV_RE = re.compile(r"(?:^|[\s(])(?:e\.g|i\.e|vs|cf|al|ex|fig|figs|eq|sec|approx)$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"<[^>]*>|[^<]+")
_VOID_TAGS = {"br", "img", "wbr", "hr", "input"}


def _lead_end(text: str) -> int | None:
    """Where the lead of *text* ends, if it ends within it: after the stop of its first sentence, or before a colon, whichever comes first."""
    colon = _COLON_RE.search(text)
    for m in _STOP_RE.finditer(text, 0, colon.start() if colon else len(text)):
        after = text[m.end() : m.end() + 1]
        if _ABBREV_RE.search(text, 0, m.start()):
            continue
        if not after or after.isupper() or not after.isascii() or after in "$\"'(`":
            return m.start(1)
    return colon.start() if colon else None


def _split_html(fragment: str) -> tuple[str, str]:
    """*fragment* (inline HTML) as its lead (:func:`_lead_end`) and the rest, looking for the end only outside elements."""
    depth = 0
    for m in _TOKEN_RE.finditer(fragment):
        token = m[0]
        if token.startswith("</"):
            depth -= 1
        elif token.startswith("<"):
            tag = re.match(r"<\s*(\w+)", token)
            if not token.endswith("/>") and not (tag and tag[1].lower() in _VOID_TAGS):
                depth += 1
        elif depth == 0 and (end := _lead_end(token)) is not None:
            cut = m.start() + end
            if fragment[cut:].strip():
                if fragment[cut] == ":":
                    return fragment[:cut] + _LEAD_COLON, fragment[cut + 1 :]
                return fragment[:cut], fragment[cut:]
            break
    return fragment, ""


# A colon that ends a gloss, which the stylesheets hide while the rest of the note is.
_LEAD_COLON = '<span class="lead-colon">:</span>'


def _split_lead(el: etree.Element) -> tuple[etree.Element, etree.Element]:
    """*el*'s content (which it gives up) as a gloss (its lead, :func:`_lead_end`) and the rest."""
    children = list(el)
    segments = [el.text or "", *(c.tail or "" for c in children)]
    cut = next(((i, end) for i, s in enumerate(segments) if (end := _lead_end(s)) is not None), None)
    gloss = etree.Element("span", {"class": "gloss"})
    more = etree.Element("span", {"class": "more"})
    box = gloss
    el.text = None
    for i, text in enumerate(segments):
        if i:
            child = children[i - 1]
            el.remove(child)
            child.tail = None
            box.append(child)
        if cut and i == cut[0]:
            _append_text(box, text[: cut[1]])
            text = text[cut[1] :]
            if text.startswith(":"):
                etree.SubElement(box, "span", {"class": "lead-colon"}).text = ":"
                text = text[1:]
            box = more
        _append_text(box, text)
    return gloss, more


def _append_text(box: etree.Element, text: str | None) -> None:
    """Add *text* at the end of *box*: after its last child, or as its text."""
    if not text:
        return
    if len(box):
        box[-1].tail = (box[-1].tail or "") + text
    else:
        box.text = (box.text or "") + text


class _CollectLocal(Preprocessor):
    """Read the document's own definition lists before the raw HTML is stashed away."""

    def __init__(self, md: markdown.Markdown, ext: NotesExtension):
        super().__init__(md)
        self.ext = ext

    def run(self, lines: list[str]) -> list[str]:
        self.ext.local = local_terms("\n".join(lines))
        return lines


# Where a note is never placed. Matching skips the whole subtree; a footnote marker in one
# of the float-blocking ones gets a hover-only note. A link is matched as a whole (_link).
_SKIP_TAGS = {
    "code",
    "pre",
    "sup",
    "sub",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "script",
    "style",
    "dfn",
    "abbr",
    "cite",
    "table",
    "figcaption",
    "dl",
    "summary",
    "kbd",
    "samp",
    "math",
}
_SKIP_CLASSES = {"arithmatex", "footnote", "sidenote", "admonition-title", "pending", "highlight"}
_NO_FLOAT_TAGS = {"table", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "summary", "caption"}


def _classes(el: etree.Element) -> set[str]:
    return set((el.get("class") or "").split())


def _skipped(el: etree.Element) -> bool:
    return el.tag in _SKIP_TAGS or bool(_classes(el) & _SKIP_CLASSES)


@dataclass
class _Match:
    term: Term
    start: int
    end: int
    again: bool = False  # a later use in the section, of a term that is marked at every use


@dataclass
class _Scanner:
    """First use per section (and every use of a cited work), over the text nodes of the tree in document order."""

    terms: dict[str, Term]
    pattern: re.Pattern[str] | None = None
    forms: dict[str, Term] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for t in self.terms.values():
            if t.auto:
                for f in t.forms:
                    self.forms[_norm(f)] = t
        if self.forms:
            alts = "|".join(re.escape(f).replace(r"\ ", r"\s+") for f in sorted(self.forms, key=len, reverse=True))
            self.pattern = re.compile(rf"(?<![\w-])({alts})(?:e?s)?(?![\w-])", re.IGNORECASE)

    def first(self, text: str, seen: set[str]) -> _Match | None:
        if self.pattern is None or not text:
            return None
        for m in self.pattern.finditer(text):
            t = self.forms[_norm(m[1])]
            if t.key not in seen or t.work:
                return _Match(t, m.start(), m.end(), again=t.key in seen)
        return None


class _NotesTree(Treeprocessor):
    def __init__(self, md: markdown.Markdown, ext: NotesExtension):
        super().__init__(md)
        self.ext = ext
        self.stash = md.htmlStash

    def run(self, root: etree.Element) -> None:
        parents = {c: p for p in root.iter() for c in p}
        self._sidenotes(root, parents)
        terms = {**self.ext.shared, **self.ext.local}
        if terms:
            self._explicit_terms(root, parents, terms)
            self._glossary(root, _Scanner(terms))

    # Footnotes -------------------------------------------------------------------------

    def _sidenotes(self, root: etree.Element, parents: dict[etree.Element, etree.Element]) -> None:
        div = next((el for el in root.iter("div") if "footnote" in _classes(el)), None)
        if div is None:
            return
        items = {li.get("id"): li for li in div.iter("li")}
        for n, li in enumerate(items.values(), start=1):
            li.set("value", str(n))
        placed: set[str] = set()
        for sup in list(root.iter("sup")):
            ref = sup.find("a")
            if ref is None or "footnote-ref" not in _classes(ref) or not sup.get("id", "").startswith("fnref:"):
                continue  # not a reference, or a second reference to one note (fnref2:…)
            fid = (ref.get("href") or "").removeprefix("#")
            li = items.get(fid)
            if li is None or fid in placed or any(c.tag != "p" for c in li):
                continue
            floats = not any(a.tag in _NO_FLOAT_TAGS for a in _ancestors(sup, parents))
            note = _footnote_note(ref.text or "", li, floats=floats)
            _insert_after(sup, note, parents)
            sup.set("class", "fnref")
            placed.add(fid)
            if floats:
                li.set("class", "sidenoted")
        if placed and all(li.get("class") == "sidenoted" for li in items.values()):
            div.set("class", "footnote all-sidenoted")

    # Glossary --------------------------------------------------------------------------

    def _explicit_terms(
        self, root: etree.Element, parents: dict[etree.Element, etree.Element], terms: dict[str, Term]
    ) -> None:
        """``[text](term:key)``: a link that says which term its text is a use of (``term:`` alone looks the text up)."""
        for a in list(root.iter("a")):
            href = a.get("href") or ""
            if not href.startswith("term:"):
                continue
            key = _norm(href.removeprefix("term:") or "".join(a.itertext()))
            term = terms.get(key) or next((t for t in terms.values() if key in map(_norm, t.forms)), None)
            a.tag = "dfn"
            a.attrib.clear()
            if term is None:
                continue
            a.set("class", "term explicit")
            a.set("data-term", term.key)

    def _glossary(self, root: etree.Element, scan: _Scanner) -> None:
        seen: set[str] = set()
        self._walk(root, scan, seen)

    def _walk(self, el: etree.Element, scan: _Scanner, seen: set[str]) -> None:
        """Wrap and annotate first uses under *el*: its own text, then each child and the text after it."""
        children = list(el)  # before the text is scanned, which may insert a term and its note
        el.text = self._scan_text(el, None, el.text, scan, seen)
        for child in children:
            if child.tag == "h2":
                seen.clear()  # a new section: each term is defined again at its first use
            last = child  # what the rest of the text follows: the child, or the note placed after it
            if child.tag == "dfn" and "explicit" in _classes(child):
                key = child.attrib.pop("data-term", None)
                term = scan.terms[key] if key else None
                if term and term.key not in seen:
                    seen.add(term.key)
                    if term.work:
                        _cite(child)
                    last = self._annotate(el, child, term)
                elif term and term.work:
                    child.tag = "cite"
                    child.attrib.clear()
            elif child.tag == "a":
                last = self._link(el, child, scan, seen)
            elif not _skipped(child):
                self._walk(child, scan, seen)
            last.tail = self._scan_text(el, last, last.tail, scan, seen)

    def _link(self, parent: etree.Element, a: etree.Element, scan: _Scanner, seen: set[str]) -> etree.Element:
        """Mark the first use of a term in the text of link *a*: the word gets its marker inside the link, and the note follows the link instead of sitting in it; returns what the rest of the text follows."""
        children = list(a)
        for i, text in enumerate([a.text, *(c.tail for c in children)]):
            if not text or isinstance(text, markdown.util.AtomicString) or (m := scan.first(text, seen)) is None:
                continue
            word = text[m.start : m.end]
            if i:
                children[i - 1].tail = text[: m.start]
            else:
                a.text = text[: m.start]
            el = etree.Element("cite" if m.again else "dfn", {} if m.again else {"class": "term"})
            if m.again:
                el.text = word
            elif m.term.work:
                etree.SubElement(el, "cite").text = word
            else:
                el.text = word
            el.tail = text[m.end :]
            a.insert(i, el)
            if m.again:
                return a
            seen.add(m.term.key)
            return self._annotate(parent, el, m.term, after=a)
        # The use is inside the link's own markup (code, emphasis): the link is the marked word.
        m = scan.first("".join(a.itertext()), seen)
        if m is None:
            return a
        if m.term.work:
            _cite(a, m)
        if m.again:
            return a
        seen.add(m.term.key)
        dfn = etree.Element("dfn", {"class": "term"})
        parent.insert(list(parent).index(a), dfn)
        parent.remove(a)
        dfn.append(a)
        dfn.tail, a.tail = a.tail, None
        return self._annotate(parent, dfn, m.term)

    def _scan_text(
        self, parent: etree.Element, before: etree.Element | None, text: str | None, scan: _Scanner, seen: set[str]
    ) -> str | None:
        """Mark the first use of each unseen term in *text* (``parent.text`` when *before* is None, else ``before.tail``); returns what stays as that string."""
        if not text or isinstance(text, markdown.util.AtomicString):
            return text
        m = scan.first(text, seen)
        if m is None:
            return text
        word, rest = text[m.start : m.end], text[m.end :]
        idx = 0 if before is None else list(parent).index(before) + 1
        if m.again:
            cite = etree.Element("cite")
            cite.text = word
            parent.insert(idx, cite)
            cite.tail = self._scan_text(parent, cite, rest, scan, seen)
            return text[: m.start]
        seen.add(m.term.key)
        dfn = etree.Element("dfn", {"class": "term"})
        if m.term.work:
            etree.SubElement(dfn, "cite").text = word
        else:
            dfn.text = word
        dfn.tail = rest
        parent.insert(idx, dfn)
        last = self._annotate(parent, dfn, m.term)
        # The rest of the string follows the note, and may hold another term's first use.
        last.tail = self._scan_text(parent, last, last.tail, scan, seen)
        return text[: m.start]

    def _annotate(
        self, parent: etree.Element, dfn: etree.Element, term: Term, after: etree.Element | None = None
    ) -> etree.Element:
        """Give *dfn* its marker and place the term's note after it in *parent*, or after *after* (a link that holds *dfn*); returns what the rest of the text follows."""
        if after is None:
            dfn.set("tabindex", "0")  # a link that holds the term takes the focus itself
        _ring(dfn)
        anchor = after if after is not None else dfn
        note = etree.Element("span", {"class": "sidenote glossnote", "role": "note", "tabindex": "-1"})
        name = etree.SubElement(note, "span", {"class": "glossnote-term"})
        name.text = self.stash.store(term.label) if term.label else term.name
        if term.work:
            _cite(name)
        name.tail = " "
        lead, rest = term.parts()
        etree.SubElement(note, "span", {"class": "gloss"}).text = self.stash.store(lead)
        if rest.strip():
            etree.SubElement(note, "span", {"class": "more"}).text = self.stash.store(rest)
        idx = list(parent).index(anchor)
        note.tail = anchor.tail
        anchor.tail = None
        parent.insert(idx + 1, note)
        return _keep_with_stop(parent, anchor, note)


# The marker: a small raised ring after the term, drawn by the stylesheet (docs/report.css).
_RING_CLASS = "term-ring"
# The last word of a term with its ring, which a line must not break between.
_END_CLASS = "term-end"
# A term (or the link that holds it), its note, and the stop after them, which a line must not break between.
_KEEP_CLASS = "term-keep"
_LAST_WORD_RE = re.compile(r"(\S+)(\s*)$")
_STOP_AFTER_RE = re.compile(r"[.,;:!?)\]}\u2019\u201d'\"\u2026]+")


def _ring(dfn: etree.Element) -> None:
    """Put the ring after the last word in *dfn*, with that word, so that a line cannot break between them."""
    ring = etree.Element("span", {"class": _RING_CLASS, "aria-hidden": "true"})
    end = etree.Element("span", {"class": _END_CLASS})
    end.append(ring)
    if not _end_last_word(dfn, end):
        dfn.append(ring)


def _end_last_word(el: etree.Element, end: etree.Element) -> bool:
    """Move the last word of the text under *el* into *end* (which already holds the ring) in place; False when there is no word."""
    for child in reversed(list(el)):
        if (m := _LAST_WORD_RE.search(child.tail or "")) is not None:
            text = child.tail or ""
            child.tail = text[: m.start()]
            end.text, end.tail = m[1], m[2]
            el.insert(list(el).index(child) + 1, end)
            return True
        if child.tag in {"code", "kbd", "samp"} or _classes(child) & {"arithmatex"}:
            # Markup that is a word of its own: it goes in with the ring as it is.
            idx = list(el).index(child)
            el.remove(child)
            end.insert(0, child)
            end.tail, child.tail = child.tail, None
            el.insert(idx, end)
            return True
        if _end_last_word(child, end):
            return True
    if (m := _LAST_WORD_RE.search(el.text or "")) is not None:
        text = el.text or ""
        el.text = text[: m.start()]
        end.text, end.tail = m[1], m[2]
        el.insert(0, end)
        return True
    return False


def _keep_with_stop(parent: etree.Element, anchor: etree.Element, note: etree.Element) -> etree.Element:
    """When punctuation follows the note with no space (``removal.``), keep it with *anchor* and the note on one line; returns what the rest of the text follows."""
    tail = note.tail or ""
    stop = _STOP_AFTER_RE.match(tail)
    if stop is None:
        return note
    keep = etree.Element("span", {"class": _KEEP_CLASS})
    idx = list(parent).index(anchor)
    parent.remove(anchor)
    parent.remove(note)
    keep.extend([anchor, note])
    note.tail, keep.tail = stop[0], tail[stop.end() :]
    parent.insert(idx, keep)
    return keep


def _cite(el: etree.Element, m: _Match | None = None) -> None:
    """Put what *el* holds in a ``<cite>``: the span of match *m* when *el* holds only text, and otherwise all of it."""
    cite = etree.Element("cite")
    if m is not None and len(el) == 0 and el.text:
        text = el.text
        el.text, cite.text, cite.tail = text[: m.start], text[m.start : m.end], text[m.end :]
    else:
        cite.text, el.text = el.text, None
        cite.extend(list(el))
        for child in list(el):
            el.remove(child)
    el.append(cite)


def _footnote_note(number: str, li: etree.Element, *, floats: bool) -> etree.Element:
    """The note for footnote *li*, without the ↩ back to the text: its number, the lead of its first paragraph as the gloss, then the rest, with each later paragraph as a span."""
    note = etree.Element(
        "span", {"class": "sidenote" if floats else "sidenote popover", "role": "note", "tabindex": "-1"}
    )
    num = etree.SubElement(note, "span", {"class": "sidenote-number"})
    num.text = number
    num.tail = " "
    parts = []
    for p in li:
        part = etree.Element("span", {"class": "sidenote-p"})
        parts.append(part)
        part.text = p.text
        for child in p:
            if "footnote-backref" in _classes(child):
                _skip(child, part)
            else:
                part.append(copy.deepcopy(child))
        # The non-breaking space the list put before its ↩ (a placeholder until serialised).
        if len(part) and part[-1].tail:
            part[-1].tail = _trim(part[-1].tail)
        elif part.text:
            part.text = _trim(part.text)
    gloss, more = _split_lead(parts[0])
    note.append(gloss)
    more.extend(parts[1:])
    if len(more) or (more.text or "").strip():
        note.append(more)
    return note


def _trim(text: str) -> str:
    return text.removesuffix(NBSP_PLACEHOLDER).rstrip()


def _ancestors(el: etree.Element, parents: dict[etree.Element, etree.Element]) -> Iterator[etree.Element]:
    node = parents.get(el)
    while node is not None:
        yield node
        node = parents.get(node)


def _insert_after(el: etree.Element, new: etree.Element, parents: dict[etree.Element, etree.Element]) -> None:
    parent = parents[el]
    parent.insert(list(parent).index(el) + 1, new)
    new.tail, el.tail = el.tail, None
    parents[new] = parent


def _skip(child: etree.Element, into: etree.Element) -> None:
    """Leave *child* out of a copy being built in *into*, keeping the text that follows it."""
    _append_text(into, child.tail)


class NotesExtension(Extension):
    """Footnotes as sidenotes, and defined terms annotated at first use per section; *glossary* is the shared dictionary (:func:`load_glossary`)."""

    def __init__(self, glossary: dict[str, Term] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.shared = glossary or {}
        self.local: dict[str, Term] = {}

    def extendMarkdown(self, md: markdown.Markdown) -> None:
        md.registerExtension(self)
        md.preprocessors.register(_CollectLocal(md, self), "lit-glossary", 35)
        # After inline (20) and the footnote tree (50, 15), so the notes copy finished markup;
        # before toc (5), which only reads headings, and unescape (0), which then covers the copies too.
        md.treeprocessors.register(_NotesTree(md, self), "lit-notes", 7)

    def reset(self) -> None:
        self.local = {}

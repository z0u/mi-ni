---
name: sci-report
description: |
  What an experiment report is: the exploratory and preregistered shapes, their templates and exemplars, the writing conventions, the lede, and the notes that carry review decisions between rounds. Read before drafting or reviewing a report or a plan.
---

This is about the document. How a report moves from idea to merge, and who reviews it when, is in the `science` skill. Load the `writing`, `style-terms`, and `style-fig` skills too before writing a report.

## Shapes and sections

Sections carry a short label in their heading, and the index under the lede uses it:

E*n*
:   An exploratory section: one question, looked at one way, with what we saw and what we make of it.

H*n*
:   A hypothesis in a preregistered report: its frozen prediction, then what we saw and a verdict.

S*n*
:   A preregistered procedure with no prediction of its own, such as a scout whose frozen rule picks what a later stage confirms.

The two shapes differ in these ways:

| | Exploratory | Preregistered |
| --- | --- | --- |
| Template | [template-explore.py](references/template-explore.py) | [template-prereg.py](references/template-prereg.py) |
| Guide | the example-evidence [exemplar](references/exemplar-example-evidence.md) | [preregistration.md](references/preregistration.md), and [surveys.md](references/surveys.md) for a survey |
| Opening | lede, then one paragraph on where the question came from and what the report reads or runs | lede and intro |
| Index | `Observations`: one line per E section, what we saw | `Findings`: one line per H or S section, with its verdict |
| Context | `Scope and method`: the runs and data, how they were made, how far a difference can be trusted, what was left out; then the measurements | `Why this experiment`, the runs, and the measurements |
| Sections | three or so E sections | one per H or S, with E sections for planned exploratory analyses |
| Verdicts and `Decision` | none | a verdict per H; `Decision` if the experiment chooses something |
| Method | only detail that changes how a reader takes a result | last |
| Length | about eight printed pages | as short as the hypotheses allow |

An exploratory report asks one question, ideally a puzzle a reader can hold in mind, and each E section asks the thing the last one left open. A section opens with its question, shows one figure or table, says what we saw, and says what we make of it. A section that doesn't feed the discussion belongs in another report, or nowhere, and a draft that runs well past eight pages is probably two questions. Choices the results inform are made with the human afterwards, and stay out of the report.

The report starts as the plan. Before anything runs, fill in the template with the question, where it came from, the runs or stored data and what each comparison separates, the measurements, and the question each section will ask, leaving the results as `TODO`. Put the cost in the PR description. That file is what the assumptions review reads and the human agrees to, and once results exist, the same file becomes the report. An exploratory plan isn't frozen, so it can change as the results come in; say so in the PR when it does.

## Writing any report

Write the whole report the way you would explain it to a colleague over lunch. Lead with what we found in one plain sentence, say what a number means before giving it, and use the same everyday words for a thing throughout (the model forgets the concept; the output stops depending on it) rather than the names of the statistics. When statistics are used, gloss each once in a phrase. Sentence-level polish doesn't change the register a draft was written in, so start in this one.

A report has three kinds of material, and each does one job. Tables are quantitative: they hold the numbers. Prose is qualitative: it says what they mean, in words: "the earlier examples barely count". Figures sit between the two, so a reader sees the size of a thing without reading digits. Nearly every table gets a figure beside it, because a table on its own looks like a wall of text.

Most numbers don't belong in prose. A sentence with three numbers in it is one a reader's eyes slide past. So each section uses one main measure, says which in its first paragraph, and gives any second measure in parentheses. Where a word gives the size ("little", "about as wide as the seed range"), use the word and let the figure show the digits. A coordinate the reader looks up, a constant of the apparatus, or a value they could take from a nearby table goes in that table, and the prose points at it.

Say what we make of each result where it appears, and how sure we are: "fits without proving", "may account for it, though one run is not enough". Keep reasons and caveats beside the claim they support too, so nothing is said twice. The discussion then interprets. It can point back to a result, but it doesn't quote the number again, since that lives in the result section and in the index under the lede. What a result would mean for a design can be said as a conditional ("if this holds, a shorter schedule would ..."). What we do next stays out of the report, unless a frozen rule already decided it.

A bare "(H3)" means this report, and a section of another report takes that report's name: "H3 of the gpt-sweep report".

Other experiments are named through a `## References` section at the end, before the glossary: a definition list with one entry per experiment the report mentions. The term is the experiment's short name, linked to its report, and the definition is what it found that this report relies on, as one sentence that stands on its own (it is the gloss on paper). The renderer puts that sentence in the margin beside the first mention in each section, linked or not, so the prose can say "the gpt-sweep experiment" and move on without recapping it. Write the measurements as a definition list too, for the same reason. The syntax is in `style-md`.

For the register, read the `writing` skill, [references/exemplar-example-evidence.md](references/exemplar-example-evidence.md) (a whole report), and [references/exemplar-explanation.md](references/exemplar-explanation.md) (how to explain a mechanism).

### The lede (tl;dr)

A report opens with one, just under the title and above the intro prose:

```md
# A wider model and a longer warmup

/// tip |
<!-- lede -->
Doubling the model width and extending the learning-rate warmup both steadied training, and their effects stacked. Most of the gain came from the warmup: the wider model alone left the loss spikes where they were and lowered the final loss by less.
///
```

Two or three sentences: what we tried, and which way it came out, with the verdict sentence inside the box. It orients someone deciding whether to read on, so keep numbers, hypothesis IDs, thresholds, and caveats out of it. Whatever else the opening has to say (what moved, what did not, where the operating point lands) goes in a normal paragraph just under the box, and the analysis sections and the discussion carry the full accounting. Left to itself this box grows into a second conclusion; if a sentence in it would also belong in the discussion, cut it.

The title is empty (`/// tip |`) so the box reads as a lede rather than a labelled aside, and the `<!-- lede -->` comment keeps the marker greppable (older reports have `<!-- tl;dr -->`). In a preregistration draft, write the "what we tried" half, and replace it with the whole lede once the outcome is known.

The index of results follows the lede and the paragraph under it: `Observations` in an exploratory report, and `Findings`, with verdicts, in a preregistered one.

## Designing the experiment

The checks a plan should pass are in [references/design.md](references/design.md). The assumptions review applies them, and the drafter should too.

## Notes between review rounds

Reports go through several fresh-eyes review rounds, each reader starting from the report alone. `REVIEW` notes are how one round's decisions reach the next.

**Leave a `REVIEW` note wherever a review changes a claim:** a threshold, a verdict, a scope, or a wording that changes what is being asserted. Typos and prose polish don't need one. Say what the change was, why, and what a later reader should check to disagree with it. Usually a Python comment in the cell:

```python
# REVIEW: narrowed "the effect transfers" to "transfers at layer 4" — H2 only
# measures layer 4, so the broader claim outruns the data. Verify: if the sweep
# in the exploratory section covers other layers, this can widen again.
```

An HTML comment inside a Markdown string works when the note has to sit beside one specific paragraph; it stays invisible in the render. Make it visible only when a reader of the published report benefits from it. The marker is greppable either way, so a review pass can find every prior decision before touching the same text.

**A decision left for the human goes in a box they can see.** The human reviews drafts as printed PDFs, where comments don't show, so a choice that waits on them (a threshold to confirm, a rule to keep or drop) goes in an admonition titled `Open decision`, beside the text it concerns:

```md
/// admonition | Open decision
Criterion (b) uses the seed band, so it would also catch a small real cost we might accept. The alternative is a fixed margin of 0.015. To check: the gaps on the old recipe sat inside its seed spread.
///
```

Say what is open, the alternative, and what to check, as for a `REVIEW` note. Once the human decides, fold the outcome into the text (with a `REVIEW` note if it changed a claim) and delete the box. None survives to the merge (or to the freeze, in a preregistered report), and the marker is greppable, like `TODO`.

**A note should only record the change and its warrant:** what the report now claims, and why that follows from the data. It is the same category of thing as a code comment explaining a non-obvious invariant, which is why the next round may read it. It leaves out judgments of the report's quality, the confidence of a round, and anything phrased as "I suspect" or "this felt weak", since those would steer the next reader. Observations of that kind go in the round's own report, under `Tensions`, where they reach the lead and stop.

**A note you would reverse is a finding.** Wanting to undo a recorded decision usually means the claim is doing two jobs at once, and each reviewer is right about a different one. Say so, name both readings, and stop. The resolution is structural (split the hypothesis into two tracks, drop one, or state the scope that separates them) and it needs the human, because it changes what the experiment claims.

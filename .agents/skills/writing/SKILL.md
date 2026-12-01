---
name: writing
description: |
  Writing style for composing text. Use for any prose: Markdown, GitHub issues & PRs, proposals, and technical writing such as academic papers. Improves collaboration effectiveness.
---

Write with a clear, correct, and understated style: considered but conversational, precise but not stuffy. Use the first person and voice uncertainty.

Characteristics:

- Oxford comma; straight (not "smart") quotes, em-dashes sparingly (prefer other punctuation).
- Calibrate confidence to the evidence: plain declaratives for what was measured or observed. Show how strongly a claim is made: "would start to matter" is weaker than "matters".
- Verbs agree with which direction is good. Containment, decay and retention run downward, so "no condition reaches 0.1" reads backwards; "falls to" does not.
- A term the reader may not know gets a short plain-English definition: a glossary term if it comes up again (shown beside its first use in each section; see `style-md`), else a footnote. Figure captions stay pure legend.
- Another experiment is named by its short name ("the gpt-sweep experiment"), with a one-line summary of what it found in a `References` list at the end, so the summary shows beside each mention (see `sci-report` and `style-md`). A design doc or other page names other work the same way.
- Plain connectives to continue a thought: "So", "But", etc.
- American spelling and double quotes to match the convention in scientific literature.
- Alt text for all images: aids vision-impaired people and LLMs alike (see the alt-text skill).

Anti-patterns:
- Statistic names standing in for the thing they measure, and verbs like "reads as" and "carries" where "is" or "has" would do

- Business jargon and bombast, evocative headings, narrated paragraph openers
- Adversarial or aggressive framing
- Excessive use of lists, em dashes, and bold and italic text
- Contrastive conclusions and verdict kickers
- Committing to unplanned future work
- Possessives on abstract terms
- Set-piece lead-ins that announce a hedge or a question ("We hold this loosely:", "One question stays open:"); give the reason, or ask the question
- Digits where a word gives the size ("added little"), and more than one kind of number in a paragraph
- A trailing clause that restates what the sentence already said

## Pacing and structure

- Short paragraphs
- Say what's coming up to prime the reader
- State results where they first become visible
- Keep commentary adjacent to what it explains; introduce a figure in a paragraph before, put interpretation afterward rather than in the caption
- Cut tangents; don't repeat information in several sections

## Clarity

Write the explanation a colleague would get over lunch, and start from that draft. Lead with the finding in one plain sentence, say what a number means before giving it, and use the same everyday word for a thing throughout rather than switching to the statistic's name.

Write plain English, as though explaining to an intelligent person with technical skill who is _not_ an expert in machine learning. Allow the reader to infer information from figures, context, and a few exemplar results; draw their attention to key details.

## Formatting and structure

Use normal-weight sentence case for headings and descriptive lists.

```patch
- # Experiment Design
-
- - **Foo Bar:** baz
+ # Experiment design
+
+ - Foo bar: baz
```

Prefer paragraphs for nuanced or complex explanations; use lists sparingly, for summarizing steps or where clarity benefits from the structure.

Emphasis is distracting to read, so it is reserved for specific jobs. Concepts like _red_ take italics whenever they appear. Named terms take italics on first use in a section, and again later only if the role of the word would otherwise be ambiguous — to distinguish _gate_ the threshold from "the gate on the residual step", say. Inline list markers like **(a)** and **Left:** should be bold, but only if they are short. Paragraph headings may be bolded instead of using a 4th or 5th-level heading. Try to avoid it though. Never use bold or italics for other emphasis. The user will add them if necessary.

For syntax conventions, refer to the relevant `style-*` skill.

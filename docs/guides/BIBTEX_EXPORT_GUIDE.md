# BibTeX Export Guide

![BibTeX export demo](../assets/bibtex-export.gif)

`BibTeXExporter` converts `Document`, `Chunk`, and `SearchResult` records into
BibTeX bibliography entries using title and common scholarly metadata fields
(`authors`, `year`, `journal`/`venue`, `doi`). Inspired by
[Zotero](https://www.zotero.org/) and
[PaperQA](https://github.com/Future-House/paper-qa) citation workflows.
This model-independent local transform makes no network calls and is distinct
from retrieval gates and live DOI connectors. For optional generation providers
and dated current-model guidance, see [Provider models](PROVIDER_MODELS_GUIDE.md).

## Usage

For a ranked list of `SearchResult` objects:

```python
from retrieval.bibtex_export import BibTeXExporter

exporter = BibTeXExporter()
bib = exporter.export_results(ranked_hits)
# or: exporter.export_documents(docs) / exporter.export_chunks(chunks)
```

To reproduce the demo's second entry without running a search, pass a single
`Document`. Use explicit separators between authors so the commas within
`Family, Given` names stay intact:

```python
from retrieval.bibtex_export import BibTeXExporter
from retrieval.models import Document

paper = Document(
    document_id="p2",
    title="Deep learning",
    text="",
    source="demo",
    metadata={
        "authors": "LeCun, Yann; Bengio, Yoshua | Hinton, Geoffrey",
        "year": "2015",
        "journal": "Nature",
    },
)
print(BibTeXExporter().export_document(paper))
```

```bibtex
@article{p2,
  title = {Deep learning},
  author = {LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  year = {2015},
  journal = {Nature}
}
```

## Identity, ordering, and citation keys

Collections deduplicate **exact** `document_id` strings, consistent with the
stored corpus. Case and whitespace are significant: `Paper`, `paper`, and
` paper` remain distinct records. Documents/chunks retain the first occurrence;
search results retain the highest-scoring occurrence, with the first winning
ties, then sort by descending score. Inputs are not mutated.

Citation keys still derive from the first available DOI or document ID using
the existing lowercase alphanumeric/underscore normalization. Collection
exports now disambiguate collisions with `_2`, `_3`, and subsequent suffixes.
All natural keys are reserved first: exporting `paper-a`, `paper_a`, and
`paper_a_2` yields `paper_a`, `paper_a_3`, and `paper_a_2`, respectively. A shared
DOI does not silently merge two distinct document identities.

Keys are deterministic for the same ordered collection, not persistent global
identifiers across different selections or reordered inputs. Single-record
exports and noncolliding collection keys retain their existing form. Export a
whole bibliography in one collection call rather than concatenating separate
single-record exports, which cannot coordinate their keys.

## Braces and backslashes in field values

Every field value is written inside braces. BibTeX and Biber end a value at the
brace that balances its opening brace, and they count every `{` and `}`, even
one after a backslash. The exporter therefore:

- writes a backslash as `{\textbackslash}` in text fields and doubles it in the
  verbatim `doi` and `url` fields (see
  [LaTeX special characters](#latex-special-characters));
- writes a matched pair of literal braces as escaped braces, as before:
  `Analysis of {DNA} repair` becomes `Analysis of \{DNA\} repair`;
- writes an unmatched brace as the balanced LaTeX group `{\textbraceleft}` or
  `{\textbraceright}`, which prints a literal brace.

Untrusted metadata therefore cannot end a field early, forge another field
such as `author`, or swallow the following fields and entries:

```text
title:  Sets } , author = {Injected Person
BibTeX: title = {Sets {\textbraceright} , author = {\textbraceleft}Injected Person},
```

The rule applies to every exported field. Importers that instead treat `\{`
and `\}` as escaped characters read exactly the same field boundaries.
Verbatim fields such as biblatex's `doi` and `url` show escapes and groups
literally, so compare them with the original metadata.

## LaTeX special characters

BibTeX copies field text into the `.bbl` file that LaTeX typesets, so raw TeX
special characters in captured metadata used to break the bibliography. `%`
commented out the rest of the field (with biblatex, the whole bibliography could
disappear), `&` and `#` stopped LaTeX with errors, `$`, `_`, and `^` switched to
or required math mode, `~` printed as a space, and a doubled backslash became a
line break. Text fields (`title`, `author`, `year`, and `journal` or
`booktitle`) therefore escape them, so each prints as the captured character:

| Captured | Written in text fields |
| --- | --- |
| `%` `&` `#` `$` `_` | `\%` `\&` `\#` `\$` `\_` |
| `~` | `{\textasciitilde}` |
| `^` | `{\textasciicircum}` |
| `\` | `{\textbackslash}` |

An already escaped `\%`, `\&`, `\#`, `\$`, or `\_` is kept as written, so
`R\&D` stays `R\&D` instead of becoming `R\\&D`. Every other backslash is
literal text, including one before a brace or a command name. LaTeX markup such
as `$\alpha$` therefore prints as captured instead of rendering as math; edit
such entries in your reference manager if you want math.

`doi` and `url` stay verbatim. biblatex types `doi` as a verbatim field and
`url` as a URI field and typesets both with URL commands such as `\url`; BibTeX
styles that print them, for example natbib's `plainnat`, use `\url` and `\doi`.
A raw `%`, `&`, `#`, `_`, or `~` is correct there, while a pre-escaped `\%` would
print its backslash and break the link. Only the brace rules above, with doubled
backslashes, apply to these two fields:

```text
title:  Effect sizes with 95% CI for R&D
BibTeX: title = {Effect sizes with 95\% CI for R\&D},
doi:    10.1007/978-3-030-58452-8_13
BibTeX: doi = {10.1007/978-3-030-58452-8_13},
url:    https://example.org/search?q=a%20b&lang=en#sec_2
BibTeX: url = {https://example.org/search?q=a%20b&lang=en#sec_2}
```

## Metadata limitations

The exporter uses supplied metadata, not a verified citation registry. Author
and year parsing remain heuristic; review imported references in your reference
manager before publication. The escaping above keeps entries structurally intact
and prints captured text literally. It does not turn LaTeX math, HTML tags, or
other markup in metadata into formatting. No DOI, author, publication status, or
scientific claim is verified.

### How author names are separated

The exporter reads `authors`, falling back to `author` if `authors` is blank
or missing. It splits on `;` and `|`, then on `and` surrounded by whitespace
(case-insensitive). You can mix these separators. The exporter joins the
resulting names with BibTeX's lowercase `and`.

Within each segment, the exporter trims whitespace and trailing commas (so
`Ada Lovelace, Alan Turing, and Grace Hopper` gives three authors). It skips
comma splitting if the segment contains `{`, `}` or `=`. Otherwise it considers
the nonempty comma-separated parts in this order:

1. If the parts form pairs and every second part consists of initials, keep
   each pair together: `Doe, J.-P., Smith, A. B.` becomes
   `Doe, J.-P. and Smith, A. B.`. Initials must be single uppercase letters
   separated by periods, hyphens or whitespace (`A.B.` qualifies, `AB` does not).
2. With exactly two parts and a one-word first part, keep one `Family, Given`
   name: `Lovelace, Ada` and `Turing, Alan M.` each describe one person.
3. If every part has at least two words, treat each as a separate name:
   `Ada Lovelace, Alan Turing` becomes `Ada Lovelace and Alan Turing`.
4. Otherwise, leave the segment intact. `Vaswani, Shazeer, Parmar` is ambiguous
   and does **not** produce three authors. Write `Vaswani; Shazeer; Parmar`
   if you mean three surnames.

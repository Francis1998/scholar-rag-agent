# Check and translate a search strategy

A systematic review starts with a Boolean query, such as `asthma[tiab] AND child*[tiab]`. The
same search then has to run in several databases that use different syntax and read the same
words in a different order. This tool checks a PubMed query for mistakes and writes the
equivalent query for Web of Science Core Collection and Scopus.

It runs offline. It calls no database and no model, and it stores nothing. It cannot tell you
how many records a query finds.

![The strategy command warns about mixed operators, writes Web of Science and Scopus queries, asks for a decision about a MeSH heading and refuses three mistakes](../assets/search-strategy.gif)

The GIF is drawn from real command output. The [transcript](../assets/search-strategy.txt) has
the same text.

## Quick start

From the checkout root, with Python 3.11+ and `uv`:

```bash
uv sync --locked --extra dev --python 3.12
uv run scholar-rag-strategy '"sleep apnea"[tiab] OR insomnia[tiab] AND child*[tiab]'
```

Put single quotes around the query so that your shell leaves `"` and `*` alone. For a long
query, save it in a text file. Line breaks count as spaces.

```bash
uv run scholar-rag-strategy --file query.txt
uv run scholar-rag-strategy --file query.txt --format json > strategy.json
```

| Exit code | Meaning |
| --- | --- |
| 0 | No lint errors. There can still be warnings and manual decisions. |
| 1 | At least one lint error. Nothing was translated. |
| 2 | No query, or a file that cannot be read. |

## Why the operator order matters

PubMed [processes operators from left to right](https://pubmed.ncbi.nlm.nih.gov/help/#combining-with-boolean-operators).
The other two databases rank the operators:

| Database | Order | `a OR b AND c` means |
| --- | --- | --- |
| PubMed | Left to right | `(a OR b) AND c` |
| [Web of Science](https://webofscience.zendesk.com/hc/en-us/articles/20016122409105-Search-Operators) | NOT, then AND, then OR | `a OR (b AND c)` |
| [Scopus](https://dev.elsevier.com/sc_search_tips.html) | OR, then AND, then AND NOT | `(a OR b) AND c` |

The Scopus page also says that its order "will be updated" in 2026. Every query this tool writes
has parentheses around each group, so its meaning depends on none of these orders.

The difference is large. On 2026-12-29 PubMed found 8,385 records for the quick start query and
the same 8,385 for the version with parentheses that this tool writes. Reading AND first, as Web
of Science does, means `"sleep apnea"[tiab] OR (insomnia[tiab] AND child*[tiab])`. PubMed found
53,860 records for that.

If you mix OR with AND or NOT without parentheses, you get the warning `MIXED_OPERATORS`. The
output keeps what PubMed does with your query. Check that this is also what you meant.

## Worked example

You want studies of sleep apnea in children, published from 2015 to 2026:

```bash
uv run scholar-rag-strategy \
  '("sleep apnea"[tiab] OR "Sleep Apnea Syndromes"[Mesh]) AND child*[tw] AND 2015:2026[dp]'
```

The Web of Science part of the output is:

```text
Web of Science (NOT READY, 1 manual decision, 1 approximation)
  ((TI=("sleep apnea") OR AB=("sleep apnea") OR AK=("sleep apnea")) OR <<MANUAL 1: "Sleep Apnea Syndromes"[mh]>>) AND TS=(child*) AND PY=(2015-2026)
  manual 1 MESH_NO_EQUIVALENT: "Sleep Apnea Syndromes"[mh]
    This searches headings that MEDLINE indexers assign. Web of Science has no equivalent field. Replace it with free-text synonyms, or leave it out and report that.
  approximate FIELD_DIFFERS: child*[tw]
    [tw] also searches MeSH terms, publication types and substance names. TS= has none of these and adds Keywords Plus.
  check YEAR_MEANING: 2015:2026[dp]
    PubMed matches the print or the electronic date. PY= matches the final or the early-access year. Records near the limits can differ.
```

Now decide what replaces the MeSH heading. PubMed's heading also finds papers that use other
words for the same condition, so you add those words to the PubMed query:

```bash
uv run scholar-rag-strategy \
  '("sleep apnea"[tiab] OR "sleep apnoea"[tiab] OR "sleep disordered breathing"[tiab]) AND child*[tiab] AND 2015:2026[dp]'
```

Both translations are now `ready`. Run them, export the results, and
[import the files as references](REFERENCE_IMPORT_GUIDE.md). Record the exact query for each
database, the date you ran it and any heading you left out. The
[PRISMA-S checklist](https://doi.org/10.1186/s13643-020-01542-z) asks for the full strategy of
every database.

You may keep the MeSH heading in PubMed and use the free-text query elsewhere. Then report two
different strategies.

## How to read the result

- **`pubmed`**: your query with explicit parentheses and short field tags. PubMed reads it the
  same way as your input.
- **`ready`**: true when no manual decision is left. It does not mean that nothing differs; read
  the notes.
- **`query`**: the translated query. It is empty (`null`) until `ready` is true, so a script
  cannot run an incomplete search by accident.
- **`draft`**: the translated query with `<<MANUAL 1: ...>>` where a decision is missing.
- **`notes`**: what you must decide (`manual`), what the target searches differently
  (`approximate`) and what to compare by hand (`check`).

## Field mapping

| PubMed | Web of Science | Scopus |
| --- | --- | --- |
| `[ti]` | `TI=` | `TITLE()` |
| `[tiab]` | `TI=` OR `AB=` OR `AK=` | `TITLE-ABS()` OR `AUTHKEY()` |
| `[tw]` | `TS=`, approximate | `TITLE-ABS-KEY()`, approximate |
| `smith[au]` | `AU=(smith)` | `AUTHLASTNAME(smith)` |
| `smith j[au]` or `smith, j[au]` | `AU=(smith j*)` | `AUTHOR-NAME(smith, j)` |
| `van der berg, a[au]` | `AU=(van der berg a*)` | `AUTHOR-NAME(van der berg, a)` |
| `near j[au]` (the name is an operator) | `AU=("near" j*)` | `AUTHOR-NAME(near, j)` |
| `smith ja[au]` | `AU=(smith ja*)` | Manual decision |
| `smith j a[au]`, `smith, john a[au]` | Manual decision | Manual decision |
| `"smith j"[au]` | `AU=("smith j")` | Manual decision |
| `2020[dp]` | `PY=(2020)` | `PUBYEAR = 2020` |
| `2019:2022[dp]` | `PY=(2019-2022)` | `PUBYEAR > 2018 AND PUBYEAR < 2023` |
| `2019:3000[dp]` (no end) | Manual decision | `PUBYEAR > 2018` |
| `[mh]`, `[mh:noexp]`, `[majr]`, `[majr:noexp]`, `[sh]`, `[nm]` | Manual decision | Manual decision |
| `[pt]`, `[la]`, `[sb]`, `[filter]`, `[ta]`, `[ad]`, `[ot]` | Manual decision | Manual decision |
| `[all]` or no tag | Manual decision | Manual decision |
| `a NOT b` | `a NOT b` | `a AND NOT b` |

The long names that PubMed shows also work: `[Title/Abstract]`, `[Title]`, `[Author]`,
`[Text Word]`, `[All Fields]`, `[MeSH Terms]`, `[Mesh]`, `[Publication Type]` and
`[Date - Publication]`. Write them with exactly this spacing. PubMed runs `[mh: noexp]` as `[mh]`,
which also searches the narrower headings.

Vendor pages, opened on 2026-12-29:
[PubMed User Guide](https://pubmed.ncbi.nlm.nih.gov/help/),
[Web of Science field tags](https://webofscience.zendesk.com/hc/en-us/articles/26916347018257-Web-of-Science-Core-Collection-Advanced-Search-Field-Tags),
[search rules](https://webofscience.zendesk.com/hc/en-us/articles/25350084904721-Search-Rules)
and [operators](https://webofscience.zendesk.com/hc/en-us/articles/20016122409105-Search-Operators),
[Scopus search tips](https://dev.elsevier.com/sc_search_tips.html) and
[Scopus advanced search](https://www.elsevier.support/scopus/answer/how-can-i-best-use-the-advanced-search).

Three choices need an explanation:

- **`[tiab]` includes author keywords.** The PubMed guide says that `[tiab]` searches the title,
  the abstract and author keywords. `TI= OR AB=` alone would lose the keywords. `TS=` would add
  Keywords Plus, which Web of Science generates, and `TITLE-ABS-KEY` would add index terms.
- **`[ab]` is refused.** PubMed has no abstract-only field. On 2026-12-29 it ran `asthma[ab]` as a
  search of All Fields.
- **Web of Science terms are quoted.** Without quotation marks Web of Science also searches
  other forms of a word, which a tagged PubMed term does not.

## Findings

Positions count characters from 0, and the end position is not included. Codes do not change
between releases without a changelog entry.

### Errors

| Code | What is wrong |
| --- | --- |
| `QUERY_EMPTY`, `QUERY_TOO_LONG` | There is no query, or it has more than 20,000 characters. |
| `UNBALANCED_PARENTHESES` | A parenthesis has no partner. PubMed ignores it, which can change the meaning. |
| `UNBALANCED_QUOTES`, `UNBALANCED_BRACKETS` | A quotation mark or field tag is not closed. |
| `EMPTY_GROUP` | Parentheses contain no term. |
| `MISSING_TERM` | An operator has no term before or after it, or a term has no letters or numbers. PubMed ignores the NOT in `a AND NOT b` and finds records with both. |
| `LOWERCASE_OPERATOR` | An operator is not in capitals. PubMed runs `or` and `not` as operators but can read `and` as a search word. |
| `LINE_REFERENCE` | `#1 AND #2` refers to your PubMed history. Paste the text of each line in parentheses. |
| `UNKNOWN_FIELD` | The field tag is not in the table above. This includes `[ab]`, extra spaces such as `[mh: noexp]`, and proximity searches such as `[tiab:~2]`. |
| `FIELD_PLACEMENT` | A tag follows a parenthesis or another tag. PubMed ignores it. |
| `UNSUPPORTED_DATE` | `[dp]` needs `2020` or `2019:2022`. Months, days and "last 5 years" are refused. |
| `TRUNCATION_TOO_SHORT` | There are fewer than 4 characters before the first `*`, not counting leading punctuation. PubMed drops the `*`. |
| `UNSUPPORTED_SYNTAX` | `&`, `\|`, a colon outside `[dp]`, or a square bracket inside quotation marks. |
| `INVALID_CHARACTER` | An invisible or control character, often from a copied document. |
| `NESTING_TOO_DEEP` | There are more than 50 levels. Each change of operator counts as a level. |

### Warnings

| Code | What to check |
| --- | --- |
| `MIXED_OPERATORS` | OR is mixed with AND or NOT without parentheses. |
| `MISSING_OPERATOR` | Two terms have no operator between them. PubMed uses AND. |
| `UNTAGGED_TERM` | A term has no field tag. PubMed can expand it with automatic term mapping, which changes over time. |
| `UNQUOTED_PHRASE` | Several words share one tag without quotation marks. PubMed splits them if the phrase is not in its index. |
| `CURLY_QUOTES` | Curly marks were read as straight ones. Scopus can reject curly marks. |
| `SPECIAL_CHARACTER` | PubMed replaces a character such as `?` or `$` with a space, and so do the translations. |
| `DUPLICATE_TERM` | The same term appears twice in one OR group. |

## Notes on translations

| Code | Kind | What to do |
| --- | --- | --- |
| `MESH_NO_EQUIVALENT` | manual | Add free-text synonyms, or leave the heading out and report that. |
| `FIELD_NO_EQUIVALENT` | manual | Use a filter of the target database, or leave the term out and report that. |
| `UNFIELDED_TERM` | manual | Choose a field in the PubMed query. |
| `TRUNCATION_NOT_ACCEPTED` | manual | List the word forms. The target needs 3 characters before `*` in each word, so `"lung ca*"` works only in PubMed. Web of Science supports `*` only for the Latin alphabet. |
| `AUTHOR_FORM` | manual | Write `last initials`, with a comma after a last name of several words, or use the author search of the target database. |
| `OPEN_END_YEAR` | manual | Web of Science documents only ranges between two years. Give the year of your search. |
| `YEAR_NOT_COMBINED` | manual | Web of Science requires `PY=` to be joined to another field by AND or NOT. Rewrite a query such as `2020[dp]` or `a[ti] OR 2020[dp]`. |
| `FIELD_DIFFERS` | approximate | `[tw]` also searches MeSH terms. Expect fewer or different records, or use `[tiab]`. |
| `AUTHOR_VARIANTS` | check | Compare author results by hand. |
| `YEAR_MEANING` | check | The databases choose the year of a paper differently. Compare records near the limits. |

## Python

```python
from ingestion.search_strategy import check_search_strategy

report = check_search_strategy("asthma[tiab] OR wheez*[tiab] AND child*[tiab]")
print(report.ok, [finding.code for finding in report.findings])
print(report.pubmed)
for translation in report.translations:
    print(translation.database, translation.ready, translation.query)
```

`parse_pubmed` returns the tree and the findings, and `to_pubmed` writes a tree as PubMed syntax.
Parsing that text again gives the same tree.

## HTTP

Start the API as in the [quickstart](../../QUICKSTART.md), then send one query:

```bash
curl -s http://127.0.0.1:8000/search-strategy/check \
  -H "Content-Type: application/json" \
  -d '{"query": "asthma[tiab] AND child*[tiab]"}'
```

The response has the same fields as `--format json`. A query with lint errors is still a 200
response, with `ok` false. A body that is not JSON with one `query` of 1 to 20,000 characters is a
422, and a body over 262,144 bytes is a 413. The query is not saved, logged or repeated in error
messages.

## Limits

- The input is PubMed only, and the outputs are Web of Science Core Collection and Scopus only.
- The tests check the Boolean meaning and the field mapping. The Web of Science and Scopus
  queries were checked against the help pages, not run in the databases, which need a subscription.
- "The same meaning" covers operators and fields. The databases still differ in how they match
  words. Scopus also finds plurals and spelling variants, even inside quotation marks.
- PubMed searches a Greek letter by its name, so `β` finds `beta`, and it ignores accents. The
  translations keep the character you typed. Add the other spelling with OR.
- PubMed ignores quotation marks when a phrase is not in its phrase index. The tool cannot check
  this offline. PubMed shows a message when it happens.
- Web of Science advises year ranges of five years or less because longer ones are slow.
- A tool cannot tell whether your strategy is complete. Ask a librarian or a second searcher to
  review it.

## Similar tools

- [CoLRev search-query](https://github.com/CoLRev-Environment/search-query) is a Python package
  that also reads Web of Science and EBSCOHost queries and numbered search lines, and can save
  search files. Its documentation lists PubMed, EBSCOHost and Web of Science, but not Scopus.
- The [Polyglot Search Translator](https://sr-accelerator.com/#/polyglot) is a web tool that covers
  more databases. Its [evaluation](https://jmla.mlanet.org/ojs/jmla/article/download/834/1693)
  says that searchers still translate subject headings by hand.

Use them when you need another database.

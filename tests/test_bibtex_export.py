"""Tests for BibTeXExporter."""

import re
from pathlib import Path
from typing import Literal

import pytest
from scripts import render_guide_demos

from retrieval.bibtex_export import BibTeXExporter
from retrieval.models import Chunk, Document, SearchResult

CollectionKind = Literal["documents", "chunks", "results"]
_ENTRY = re.compile(r"@([A-Za-z]+)\s*\{\s*([^\s,{}]+)\s*,")
_FIELD = re.compile(r"\s*([A-Za-z][\w-]*)\s*=\s*")
_SEPARATOR = re.compile(r"\s*([,}])")
_ESCAPE = re.compile(
    r"\{\\text(braceleft|braceright|backslash|asciitilde|asciicircum)\}|\\([\\{}%&#$_])"
)
_ESCAPED_TEXT = {
    "braceleft": "{",
    "braceright": "}",
    "backslash": "\\",
    "asciitilde": "~",
    "asciicircum": "^",
}
# Every title has at least one brace without a partner; several also try to forge fields.
UNBALANCED_TITLES = [
    pytest.param("Sets } , author = {Injected Person", id="close-then-braced-author"),
    pytest.param('Sets } , author = "Injected Person"', id="close-then-quoted-author"),
    pytest.param("Unclosed { brace", id="unclosed-brace"),
    pytest.param("} leading and trailing {", id="reversed-pair"),
    pytest.param("{nested {DNA}} }", id="balanced-group-then-extra-close"),
    pytest.param("literal \\} after a backslash", id="backslash-before-brace"),
]
PARSERS = pytest.mark.parametrize(
    "backslash_escapes", [False, True], ids=["bibtex-brace-counting", "backslash-escaping"]
)


def _field_value(text: str, position: int, backslash_escapes: bool) -> tuple[str, int]:
    opening = text[position : position + 1]
    if opening.isdigit():
        number = re.compile(r"\d+").match(text, position)
        assert number is not None
        return number.group(0), number.end()
    if opening not in {"{", '"'}:
        raise ValueError(f"Illegal field value at {position}: {text[position : position + 40]!r}")
    depth = 0
    index = position + 1
    while index < len(text):
        character = text[index]
        if backslash_escapes and character == "\\":
            index += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            if depth == 0:
                if opening == "{":
                    return text[position + 1 : index], index + 1
                raise ValueError(f"Unbalanced brace in a quoted value at {index}")
            depth -= 1
        elif character == '"' and opening == '"' and depth == 0:
            return text[position + 1 : index], index + 1
        index += 1
    raise ValueError(f"Unterminated field value starting at {position}")


def parse_bibtex(
    text: str, *, backslash_escapes: bool = False
) -> list[tuple[str, str, dict[str, str]]]:
    """Read entries like BibTeX/Biber, which count every brace even after a backslash.

    ``backslash_escapes`` instead models importers that treat ``\\{``/``\\}`` as literal
    characters. As in BibTeX, text between entries is ignored and any "@" starts an entry.
    """
    entries = []
    position = 0
    while (start := text.find("@", position)) >= 0:
        header = _ENTRY.match(text, start)
        if header is None:
            raise ValueError(f"Malformed entry at {start}: {text[start : start + 40]!r}")
        fields: dict[str, str] = {}
        position = header.end()
        while True:
            field = _FIELD.match(text, position)
            if field is None:
                raise ValueError(
                    f"Expected a field at {position}: {text[position : position + 40]!r}"
                )
            name = field.group(1).lower()
            if name in fields:
                raise ValueError(f"Repeated field {name!r}")
            fields[name], position = _field_value(text, field.end(), backslash_escapes)
            separator = _SEPARATOR.match(text, position)
            if separator is None:
                raise ValueError(
                    f"Expected , or }} at {position}: {text[position : position + 40]!r}"
                )
            position = separator.end()
            if separator.group(1) == "}":
                break
        entries.append((header.group(1).lower(), header.group(2), fields))
    return entries


def decode_bibtex_text(value: str) -> str:
    """Invert the exporter's text escapes to compare a parsed field with its source."""
    return _ESCAPE.sub(lambda match: _ESCAPED_TEXT.get(match.group(1), match.group(2)), value)


def _document(**kwargs: str) -> Document:
    metadata = {key: value for key, value in kwargs.items() if key not in {"document_id", "title"}}
    return Document(
        document_id=kwargs.get("document_id", "doc-1"),
        title=kwargs.get("title", "Sample Title"),
        text="body",
        source="test",
        metadata=metadata,
    )


def _chunk(**kwargs: str) -> Chunk:
    metadata = {
        key: value
        for key, value in kwargs.items()
        if key not in {"chunk_id", "document_id", "title"}
    }
    return Chunk(
        chunk_id=kwargs.get("chunk_id", "c1"),
        document_id=kwargs.get("document_id", "doc-1"),
        title=kwargs.get("title", "Sample Title"),
        text="body",
        source="test",
        metadata=metadata,
    )


def _export_collection(kind: CollectionKind, documents: list[Document]) -> str:
    exporter = BibTeXExporter()
    if kind == "documents":
        return exporter.export_documents(documents)
    chunks = [
        Chunk(
            chunk_id=f"chunk-{index}",
            document_id=document.document_id,
            title=document.title,
            text=document.text,
            source=document.source,
            metadata=document.metadata,
        )
        for index, document in enumerate(documents)
    ]
    if kind == "chunks":
        return exporter.export_chunks(chunks)
    return exporter.export_results(
        [SearchResult(chunk=chunk, score=1.0, retriever="fixture") for chunk in chunks]
    )


def _entry_keys(bibtex: str) -> list[str]:
    return re.findall(r"^@\w+\{([^,\n]+),", bibtex, re.MULTILINE)


def test_export_document_article_with_doi() -> None:
    exporter = BibTeXExporter()
    entry = exporter.export_document(
        _document(
            document_id="paper-a",
            title="GraphRAG for Science",
            authors="Ada Lovelace; Alan Turing",
            year="2024",
            journal="Nature Methods",
            doi="10.1000/xyz",
        )
    )
    assert entry.startswith("@article{10_1000_xyz,")
    assert "title = {GraphRAG for Science}" in entry
    assert "author = {Ada Lovelace and Alan Turing}" in entry
    assert "year = {2024}" in entry
    assert "journal = {Nature Methods}" in entry
    assert "doi = {10.1000/xyz}" in entry


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        # bioRxiv/medRxiv connectors store the API's "Family, Initials; ..." string verbatim.
        pytest.param("Doe, J.; Smith, A.", ["Doe, J.", "Smith, A."], id="biorxiv-list"),
        pytest.param(
            "Moss, T. J.; Piha-Paul, S.; Mills Shaw, K. R.",
            ["Moss, T. J.", "Piha-Paul, S.", "Mills Shaw, K. R."],
            id="biorxiv-compound-names",
        ),
        pytest.param("Lee, B.", ["Lee, B."], id="biorxiv-single-author"),
        pytest.param("Doe, J. | Smith, A.", ["Doe, J.", "Smith, A."], id="pipe-separated"),
        pytest.param(
            "Doe, J.-P., Smith, A. B.", ["Doe, J.-P.", "Smith, A. B."], id="comma-only-initials"
        ),
        pytest.param(
            "Ada Lovelace, Alan Turing", ["Ada Lovelace", "Alan Turing"], id="comma-full-names"
        ),
        pytest.param("Lovelace A, Hopper G", ["Lovelace A", "Hopper G"], id="europe-pmc-string"),
        pytest.param("Vaswani, Ashish", ["Vaswani, Ashish"], id="single-family-given-full-name"),
        pytest.param("Turing, Alan M.", ["Turing, Alan M."], id="single-family-given-middle"),
        pytest.param(
            "Smith, J.; Doe, A. and Lee, B.",
            ["Smith, J.", "Doe, A.", "Lee, B."],
            id="semicolon-and-mixed",
        ),
        pytest.param(
            "Ada Lovelace, Alan Turing, and Grace Hopper",
            ["Ada Lovelace", "Alan Turing", "Grace Hopper"],
            id="oxford-comma-list",
        ),
        pytest.param(
            "Ada Lovelace, Alan Turing and Grace Hopper",
            ["Ada Lovelace", "Alan Turing", "Grace Hopper"],
            id="comma-then-and-list",
        ),
    ],
)
def test_author_lists_keep_family_given_names_together(authors: str, expected: list[str]) -> None:
    entry = BibTeXExporter().export_document(_document(authors=authors, year="2024"))

    [(_, _, fields)] = parse_bibtex(entry)

    assert decode_bibtex_text(fields["author"]).split(" and ") == expected


def test_bibtex_demo_preserves_three_family_given_authors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(render_guide_demos, "WORK_ROOT", tmp_path)
    demo = next(d for d in render_guide_demos.DEMOS if d.gif == "bibtex-export.gif")
    entries = parse_bibtex(render_guide_demos.run_demo(demo).stdout)

    authors = [decode_bibtex_text(fields["author"]).split(" and ") for _, _, fields in entries]
    assert authors == [
        ["Pennington, Jeffrey", "Socher, Richard", "Manning, Christopher D."],
        ["LeCun, Yann", "Bengio, Yoshua", "Hinton, Geoffrey"],
    ]


def test_export_chunk_escapes_braces() -> None:
    exporter = BibTeXExporter()
    entry = exporter.export_chunk(_chunk(title="A {braced} title", document_id="doc-brace"))
    assert "title = {A \\{braced\\} title}" in entry


@PARSERS
def test_balanced_braces_keep_their_existing_escapes(backslash_escapes: bool) -> None:
    title = "Analysis of {DNA} and {{nested}} repair"
    entry = BibTeXExporter().export_chunk(_chunk(title=title, document_id="doc-dna"))
    assert "title = {Analysis of \\{DNA\\} and \\{\\{nested\\}\\} repair}" in entry
    [(_, _, fields)] = parse_bibtex(entry, backslash_escapes=backslash_escapes)
    assert decode_bibtex_text(fields["title"]) == title


@PARSERS
@pytest.mark.parametrize("title", UNBALANCED_TITLES)
def test_unbalanced_title_braces_cannot_end_fields_or_swallow_entries(
    title: str, backslash_escapes: bool
) -> None:
    bibliography = BibTeXExporter().export_chunks(
        [
            _chunk(chunk_id="c1", document_id="hostile", title=title, year="2024"),
            _chunk(chunk_id="c2", document_id="next", title="Next paper", year="2023"),
        ]
    )

    entries = parse_bibtex(bibliography, backslash_escapes=backslash_escapes)

    assert [(kind, key, sorted(fields)) for kind, key, fields in entries] == [
        ("misc", "hostile", ["title", "year"]),
        ("misc", "next", ["title", "year"]),
    ]
    assert decode_bibtex_text(entries[0][2]["title"]) == title
    assert entries[0][2]["year"] == "2024"
    assert entries[1][2] == {"title": "Next paper", "year": "2023"}


@PARSERS
@pytest.mark.parametrize(
    "hostile",
    [
        pytest.param('x } , note = "Injected" , y {', id="forged-field"),
        pytest.param("x \\} 50% & # $ _ ~ ^ , note = {Injected} , y { \\", id="latex-specials"),
    ],
)
def test_every_field_keeps_unbalanced_braces_inside_its_own_value(
    backslash_escapes: bool, hostile: str
) -> None:
    entry = BibTeXExporter().export_document(
        _document(
            document_id="paper-1",
            title=f"Title {hostile}",
            authors=f"Ada Lovelace and {hostile}",
            year="2024",
            journal=f"Journal {hostile}",
            doi=f"10.1000/{hostile}",
            url=f"https://example.org/{hostile}",
        )
    )

    [(kind, _, fields)] = parse_bibtex(entry, backslash_escapes=backslash_escapes)

    assert kind == "article"
    assert {name: decode_bibtex_text(value) for name, value in fields.items()} == {
        "title": f"Title {hostile}",
        "author": f"Ada Lovelace and {hostile}",
        "year": "2024",
        "journal": f"Journal {hostile}",
        "doi": f"10.1000/{hostile}",
        "url": f"https://example.org/{hostile}",
    }


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        pytest.param("95% CI", "95\\% CI", id="percent-starts-comment"),
        pytest.param("R&D", "R\\&D", id="ampersand-alignment-tab"),
        pytest.param("C# code", "C\\# code", id="hash-macro-parameter"),
        pytest.param("$5 cost", "\\$5 cost", id="dollar-math-shift"),
        pytest.param("x_1", "x\\_1", id="underscore-subscript"),
        pytest.param("~2 nm", "{\\textasciitilde}2 nm", id="tilde-nonbreaking-space"),
        pytest.param("x^2", "x{\\textasciicircum}2", id="caret-superscript"),
        pytest.param("C:\\temp", "C:{\\textbackslash}temp", id="backslash-command"),
    ],
)
def test_text_fields_escape_latex_special_characters(raw: str, escaped: str) -> None:
    entry = BibTeXExporter().export_document(
        _document(title=f"Title {raw}", authors=f"Ada {raw}", year=f"n.d. {raw}", journal=raw)
    )

    [(_, _, fields)] = parse_bibtex(entry)

    assert fields == {
        "title": f"Title {escaped}",
        "author": f"Ada {escaped}",
        "year": f"n.d. {escaped}",
        "journal": escaped,
    }


def test_doi_and_url_stay_verbatim_while_text_fields_escape() -> None:
    doi = "10.1007/978-3-030-58452-8_13"
    url = "https://example.org/search?q=a%20b&lang=en#sec_2~x^y$"
    entry = BibTeXExporter().export_document(
        _document(
            title="Proc. 50% & more", journal="Workshop & Co.", type="conference", doi=doi, url=url
        )
    )

    [(kind, _, fields)] = parse_bibtex(entry)

    assert kind == "inproceedings"
    assert fields == {
        "title": "Proc. 50\\% \\& more",
        "booktitle": "Workshop \\& Co.",
        "doi": doi,
        "url": url,
    }


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        pytest.param(
            "R\\&D rose 5\\% in Q\\_1 at \\$2 per \\#3",
            "R\\&D rose 5\\% in Q\\_1 at \\$2 per \\#3",
            id="escaped-specials-kept",
        ),
        pytest.param("a\\\\&b", "a{\\textbackslash}\\&b", id="literal-backslash-then-escape"),
        pytest.param(
            "\\alpha and \\{x\\}",
            "{\\textbackslash}alpha and {\\textbackslash}\\{x{\\textbackslash}\\}",
            id="other-backslashes-are-literal",
        ),
    ],
)
def test_already_escaped_specials_are_not_escaped_twice(raw: str, escaped: str) -> None:
    entry = BibTeXExporter().export_document(_document(title=raw))

    [(_, _, fields)] = parse_bibtex(entry)

    assert fields["title"] == escaped


def test_export_results_dedupes_by_highest_score() -> None:
    exporter = BibTeXExporter()
    low = SearchResult(
        chunk=_chunk(chunk_id="a", document_id="doc-a", title="Low"),
        score=0.2,
        retriever="hybrid",
    )
    high = SearchResult(
        chunk=_chunk(chunk_id="b", document_id="doc-a", title="High", year="2023"),
        score=0.9,
        retriever="hybrid",
    )
    other = SearchResult(
        chunk=_chunk(chunk_id="c", document_id="doc-b", title="Other", year="2022"),
        score=0.5,
        retriever="hybrid",
    )
    bib = exporter.export_results([low, other, high])
    assert bib.count("@") == 2
    assert "title = {High}" in bib
    assert "title = {Low}" not in bib
    assert bib.index("High") < bib.index("Other")


def test_export_documents_skips_duplicate_ids() -> None:
    exporter = BibTeXExporter()
    first = _document(document_id="same", title="First")
    second = _document(document_id="same", title="Second")
    bib = exporter.export_documents([first, second])
    assert bib.count("@") == 1
    assert "First" in bib
    assert "Second" not in bib


def test_inproceedings_uses_booktitle() -> None:
    exporter = BibTeXExporter()
    entry = exporter.export_document(
        _document(
            document_id="conf-1",
            title="Poster",
            entry_type="inproceedings",
            venue="NeurIPS",
            year="2021",
        )
    )
    assert entry.startswith("@inproceedings{")
    assert "booktitle = {NeurIPS}" in entry


def test_year_extracted_from_published_at() -> None:
    exporter = BibTeXExporter()
    entry = exporter.export_chunk(_chunk(document_id="d1", published_at="2020-05-01"))
    assert "year = {2020}" in entry


def test_empty_collections_return_empty_string() -> None:
    exporter = BibTeXExporter()
    assert exporter.export_documents([]) == ""
    assert exporter.export_chunks([]) == ""
    assert exporter.export_results([]) == ""


def test_export_document_requires_no_provider_metadata() -> None:
    assert BibTeXExporter().export_document(_document()) == (
        "@misc{doc_1,\n  title = {Sample Title}\n}"
    )


@pytest.mark.parametrize("kind", ["documents", "chunks", "results"])
def test_collections_preserve_exact_document_identity(kind: CollectionKind) -> None:
    documents = [
        _document(document_id=identity, title=f"Title {index}")
        for index, identity in enumerate(("Paper", "paper", " paper", "paper "))
    ]
    before = [document.model_dump() for document in documents]

    bibliography = _export_collection(kind, documents)

    assert len(_entry_keys(bibliography)) == len(documents)
    assert len(set(_entry_keys(bibliography))) == len(documents)
    for index in range(len(documents)):
        assert f"title = {{Title {index}}}" in bibliography
    assert bibliography == _export_collection(kind, documents)
    assert [document.model_dump() for document in documents] == before


@pytest.mark.parametrize("kind", ["documents", "chunks", "results"])
def test_collections_disambiguate_normalized_keys(kind: CollectionKind) -> None:
    documents = [_document(document_id=identity) for identity in ("paper-a", "paper_a", "paper a")]

    assert _entry_keys(_export_collection(kind, documents)) == [
        "paper_a",
        "paper_a_2",
        "paper_a_3",
    ]


@pytest.mark.parametrize("kind", ["documents", "chunks", "results"])
@pytest.mark.parametrize("reverse", [False, True])
def test_collections_reserve_natural_suffix_keys(kind: CollectionKind, reverse: bool) -> None:
    identities = ["paper-a", "paper_a", "paper_a_2", "paper a", "paper_a_3"]
    if reverse:
        identities.reverse()
    documents = [_document(document_id=identity, title=identity) for identity in identities]

    bibliography = _export_collection(kind, documents)
    keys = _entry_keys(bibliography)

    assert len(keys) == len(set(keys)) == len(documents)
    assert keys[identities.index("paper_a_2")] == "paper_a_2"
    assert keys[identities.index("paper_a_3")] == "paper_a_3"
    assert set(keys) == {f"paper_a{suffix}" for suffix in ("", "_2", "_3", "_4", "_5")}


@pytest.mark.parametrize("kind", ["documents", "chunks", "results"])
def test_collections_preserve_documents_with_the_same_doi(kind: CollectionKind) -> None:
    documents = [
        _document(document_id=f"paper-{index}", title=f"Title {index}", doi="10.123/shared")
        for index in range(3)
    ]

    bibliography = _export_collection(kind, documents)

    assert _entry_keys(bibliography) == [
        "10_123_shared",
        "10_123_shared_2",
        "10_123_shared_3",
    ]
    assert bibliography.count("doi = {10.123/shared}") == 3


@pytest.mark.parametrize("kind", ["documents", "chunks", "results"])
def test_collections_keep_first_exact_duplicate_on_equal_scores(kind: CollectionKind) -> None:
    documents = [
        _document(document_id="same", title="First"),
        _document(document_id="same", title="Ignored duplicate"),
        _document(document_id="SAME", title="Distinct identity"),
    ]

    bibliography = _export_collection(kind, documents)

    assert _entry_keys(bibliography) == ["same", "same_2"]
    assert "title = {First}" in bibliography
    assert "title = {Distinct identity}" in bibliography
    assert "Ignored duplicate" not in bibliography


def test_results_choose_highest_score_only_within_exact_identity() -> None:
    results = [
        SearchResult(
            chunk=_chunk(chunk_id="c1", document_id="Paper", title="Low"),
            score=1.0,
            retriever="fixture",
        ),
        SearchResult(
            chunk=_chunk(chunk_id="c2", document_id="paper", title="Distinct"),
            score=2.0,
            retriever="fixture",
        ),
        SearchResult(
            chunk=_chunk(chunk_id="c3", document_id="Paper", title="High"),
            score=3.0,
            retriever="fixture",
        ),
    ]
    before = [result.model_dump() for result in results]

    bibliography = BibTeXExporter().export_results(results)

    assert _entry_keys(bibliography) == ["paper", "paper_2"]
    assert "title = {Low}" not in bibliography
    assert bibliography.index("High") < bibliography.index("Distinct")
    assert [result.model_dump() for result in results] == before

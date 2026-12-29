"""The strategy checker must keep PubMed's meaning and never hide what it cannot translate."""

import io
import itertools
import json
import logging
import random
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from scripts.check_search_strategy import main

from api.application import create_app
from api.search_strategy import MAX_BODY_BYTES
from config import Settings
from ingestion.search_strategy import (
    MAX_DEPTH,
    MAX_FINDINGS,
    MAX_QUERY_CHARACTERS,
    Group,
    Node,
    Term,
    check_search_strategy,
    parse_pubmed,
    to_pubmed,
)

Record = dict[str, frozenset[str]]
Atom = Callable[[Record, int], bool]

# An evaluator that shares no code with the parser. Higher numbers bind tighter; equal numbers
# run from left to right.
PUBMED_ORDER = {"AND": 1, "OR": 1, "NOT": 1}
WOS_ORDER = {"NOT": 3, "AND": 2, "OR": 1}
SCOPUS_ORDER = {"OR": 3, "AND": 2, "AND NOT": 1}
# Scopus announced that it will change its order; the output must not depend on it.
SCOPUS_ANNOUNCED_ORDER = {"AND NOT": 3, "AND": 2, "OR": 1}
ALL_WORDS = ("title", "abstract", "keywords")
PLACES = {
    "[ti]": ("title",),
    "[tiab]": ALL_WORDS,
    "TI=": ("title",),
    "AB=": ("abstract",),
    "AK=": ("keywords",),
    "TITLE": ("title",),
    "TITLE-ABS": ("title", "abstract"),
    "AUTHKEY": ("keywords",),
}
TOKEN = re.compile(
    r'\s*(?:(?P<tagged>"?\w+"?)(?P<tag>\[ti\]|\[tiab\])'
    r"|(?P<years>\d{4}(?::\d{4})?)\[dp\]|PY=\((?P<py>\d{4}(?:-\d{4})?)\)"
    r"|PUBYEAR (?P<relation>[<>=]) (?P<pubyear>\d{4})"
    r'|(?P<field>TI=|AB=|AK=|TITLE-ABS|TITLE|AUTHKEY)\((?P<word>"\w+")\)'
    r"|(?P<operator>AND NOT|AND|OR|NOT)|(?P<parenthesis>[()]))"
)


def _word(word: str, places: tuple[str, ...]) -> Atom:
    return lambda record, year: any(word in record[place] for place in places)


def _between(first: int, last: int) -> Atom:
    return lambda record, year: first <= year <= last


def _tokens(query: str) -> Iterator[str | Atom]:
    position = 0
    while position < len(query):
        match = TOKEN.match(query, position)
        assert match, f"unreadable output at {position}: {query[position:]}"
        position = match.end()
        if match["tagged"]:
            yield _word(match["tagged"].strip('"'), PLACES[match["tag"]])
        elif match["word"]:
            yield _word(match["word"].strip('"'), PLACES[match["field"]])
        elif match["years"] or match["py"]:
            years = [int(year) for year in re.split("[:-]", match["years"] or match["py"])]
            yield _between(years[0], years[-1])
        elif match["pubyear"]:
            year = int(match["pubyear"])
            yield _between(
                *{"<": (0, year - 1), ">": (year + 1, 9999), "=": (year, year)}[match["relation"]]
            )
        else:
            yield match["operator"] or match["parenthesis"]


def _compile(query: str, order: dict[str, int]) -> Atom:
    """Shunting-yard evaluation of a query under one database's operator order."""
    values: list[Atom] = []
    operators: list[str] = []

    def reduce() -> None:
        name, right, left = operators.pop(), values.pop(), values.pop()
        combine: dict[str, Atom] = {
            "AND": lambda record, year: left(record, year) and right(record, year),
            "OR": lambda record, year: left(record, year) or right(record, year),
        }
        combine["NOT"] = combine["AND NOT"] = lambda record, year: (
            left(record, year) and not right(record, year)
        )
        values.append(combine[name])

    for item in _tokens(query):
        if callable(item):
            values.append(item)
        elif item == "(":
            operators.append(item)
        elif item == ")":
            while operators[-1] != "(":
                reduce()
            operators.pop()
        else:
            while operators and operators[-1] != "(" and order[operators[-1]] >= order[item]:
                reduce()
            operators.append(item)
    while operators:
        reduce()
    assert len(values) == 1
    return values[0]


def _records(words: str) -> Iterator[Record]:
    """Every way to place the words in a title, an abstract and author keywords."""
    slots = [(word, place) for word in words for place in ALL_WORDS]
    for flags in itertools.product((False, True), repeat=len(slots)):
        present = [slot for slot, flag in zip(slots, flags, strict=True) if flag]
        yield {place: frozenset(w for w, p in present if p == place) for place in ALL_WORDS}


SEMANTIC_QUERIES = [
    "a[ti] OR b[ti] AND c[ti]",
    "a[ti] AND b[ti] OR c[ti]",
    "a[ti] OR b[ti] NOT c[ti]",
    "a[ti] NOT b[ti] OR c[ti]",
    "a[ti] NOT b[ti] AND c[ti]",
    "a[ti] NOT b[ti] NOT c[ti]",
    "a[ti] NOT (b[ti] NOT c[ti])",
    "a[ti] AND (b[ti] OR c[ti])",
    "a[tiab] OR b[tiab] AND c[tiab]",
    '"a"[tiab] NOT b[ti] OR c[tiab]',
    "(a[tiab] OR b[tiab]) NOT (a[tiab] AND c[ti])",
    "a[ti] OR b[ti] AND 2019:2021[dp]",
    "a[tiab] NOT 2020[dp] OR b[tiab]",
]


@pytest.mark.parametrize("query", SEMANTIC_QUERIES)
def test_every_output_means_what_pubmed_reads(query: str) -> None:
    report = check_search_strategy(query)
    assert report.pubmed is not None
    wos, scopus = report.translations
    assert wos.query and scopus.query
    original = _compile(query, PUBMED_ORDER)
    outputs = {
        "PubMed": _compile(report.pubmed, PUBMED_ORDER),
        "PubMed text under WoS order": _compile(report.pubmed, WOS_ORDER),
        "WoS": _compile(wos.query, WOS_ORDER),
        "Scopus": _compile(scopus.query, SCOPUS_ORDER),
        "Scopus, announced order": _compile(scopus.query, SCOPUS_ANNOUNCED_ORDER),
    }
    years = range(2018, 2023) if "[dp]" in query else (2020,)
    for record in _records("abc"):
        for year in years:
            expected = original(record, year)
            for name, output in outputs.items():
                assert output(record, year) == expected, (name, record, year)


def test_copying_the_query_unchanged_would_change_its_meaning() -> None:
    """The evaluator above can tell the two operator orders apart."""
    query = "a[ti] OR b[ti] AND c[ti]"
    only_a = {"title": frozenset("a"), "abstract": frozenset[str](), "keywords": frozenset[str]()}
    assert not _compile(query, PUBMED_ORDER)(only_a, 2020)
    assert _compile(query, WOS_ORDER)(only_a, 2020)


def _random_query(random_source: random.Random, depth: int = 0) -> str:
    terms = [
        "a[Title]",
        '"b c"[tiab]',
        "colo*[tw]",
        "e f",
        "smith j[au]",
        "g[mh:noexp]",
        "2019[dp]",
    ]
    parts = []
    for _ in range(random_source.randint(1, 4)):
        if depth < 4 and random_source.random() < 0.4:
            parts.append(f"({_random_query(random_source, depth + 1)})")
        else:
            parts.append(random_source.choice(terms))
    query = parts[0]
    for part in parts[1:]:
        query += random_source.choice([" AND ", " OR ", " NOT ", "\n AND\t"]) + part
    return query


def test_canonical_pubmed_parses_to_the_same_tree() -> None:
    random_source = random.Random(20261229)  # noqa: S311
    for _ in range(400):
        query = _random_query(random_source)
        tree, _ = parse_pubmed(query)
        assert tree is not None, query
        canonical = to_pubmed(tree)
        again, findings = parse_pubmed(canonical)
        assert again == tree, query
        assert to_pubmed(again) == canonical
        assert not {f.code for f in findings} & {"MIXED_OPERATORS", "MISSING_OPERATOR"}


def test_operators_are_read_from_left_to_right() -> None:
    tree, findings = parse_pubmed("a[ti] OR b[ti] AND c[ti]")
    a, b, c = (Term(name, tag="ti") for name in "abc")
    assert tree == Group("AND", (Group("OR", (a, b)), c))
    assert [(f.code, f.severity, f.start, f.end) for f in findings] == [
        ("MIXED_OPERATORS", "warning", 15, 18)
    ]
    assert parse_pubmed("a[ti] b[ti] OR c[ti]")[0] == Group("OR", (Group("AND", (a, b)), c))


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", [("QUERY_EMPTY", "error", 0, 0)]),
        ("(a[ti] OR b[ti]", [("UNBALANCED_PARENTHESES", "error", 0, 1)]),
        ("a[ti])", [("UNBALANCED_PARENTHESES", "error", 5, 6)]),
        ('a[ti] OR "b c[ti]', [("UNBALANCED_QUOTES", "error", 9, 10)]),
        ("a[ti", [("UNBALANCED_BRACKETS", "error", 1, 2)]),
        ("a[ti]]", [("UNBALANCED_BRACKETS", "error", 5, 6)]),
        ("a[ti] AND ()", [("EMPTY_GROUP", "error", 10, 12)]),
        ("a[ti] b[ti]", [("MISSING_OPERATOR", "warning", 6, 11)]),
        ("a[ti] (b[ti])", [("MISSING_OPERATOR", "warning", 6, 13)]),
        ("a[ti] or b[ti]", [("LOWERCASE_OPERATOR", "error", 6, 8)]),
        ('"bread and butter"[ti]', []),
        ("a[ti] AND", [("MISSING_TERM", "error", 6, 9)]),
        ("NOT a[ti]", [("MISSING_TERM", "error", 0, 3)]),
        ("a[ti] AND NOT b[ti]", [("MISSING_TERM", "error", 10, 13)]),
        ("a[ti] OR b[ti] NOT c[ti]", [("MIXED_OPERATORS", "warning", 15, 18)]),
        ("(a[ti] OR b[ti]) AND c[ti]", []),
        ("a[ti] AND b[ti] NOT c[ti]", []),
        ("ast*[ti]", [("TRUNCATION_TOO_SHORT", "error", 0, 8)]),
        ("*asthma[ti]", [("TRUNCATION_TOO_SHORT", "error", 0, 11)]),
        ("'HIV*'[ti]", [("TRUNCATION_TOO_SHORT", "error", 0, 10)]),
        ('"-hiv*"[ti]', [("TRUNCATION_TOO_SHORT", "error", 0, 11)]),
        ("/hiv*[ti]", [("TRUNCATION_TOO_SHORT", "error", 0, 9)]),
        ("'HIVa*'[ti]", []),
        ("hi-v*[ti]", []),
        ("asth*[ti]", []),
        ('"lung ca*"[ti]', []),
        ("asthma", [("UNTAGGED_TERM", "warning", 0, 6)]),
        ("asthma[all fields]", [("UNTAGGED_TERM", "warning", 0, 18)]),
        ("kidney  graft[tiab]", [("UNQUOTED_PHRASE", "warning", 0, 19)]),
        ("asthma[ab]", [("UNKNOWN_FIELD", "error", 6, 10)]),
        ('"hip pain"[tiab:~4]', [("UNKNOWN_FIELD", "error", 10, 19)]),
        # PubMed runs each of these tags as another search than the tag without the spaces.
        ("neoplasms[mh: noexp]", [("UNKNOWN_FIELD", "error", 9, 20)]),
        ("neoplasms[ mh:noexp ]", [("UNKNOWN_FIELD", "error", 9, 21)]),
        ("rain[title / abstract]", [("UNKNOWN_FIELD", "error", 4, 22)]),
        ("neoplasms[mesh  terms]", [("UNKNOWN_FIELD", "error", 9, 22)]),
        ("rain[ Title/Abstract ]", []),
        ("(a[ti] OR b[ti])[ti]", [("FIELD_PLACEMENT", "error", 16, 20)]),
        ("a[ti][tiab]", [("FIELD_PLACEMENT", "error", 5, 11)]),
        ("#1 AND #2", [("LINE_REFERENCE", "error", 0, 2), ("LINE_REFERENCE", "error", 7, 9)]),
        ("\u201cheart attack\u201d[ti]", [("CURLY_QUOTES", "warning", 0, 14)]),
        ('a[ti] OR b[ti] OR "A"[Title]', [("DUPLICATE_TERM", "warning", 18, 28)]),
        ("a[ti] OR a[tiab]", []),
        ("a[ti] & b[ti]", [("UNSUPPORTED_SYNTAX", "error", 6, 7)]),
        ("covid:19[ti]", [("UNSUPPORTED_SYNTAX", "error", 0, 12)]),
        ('"il-6 [human]"[ti]', [("UNSUPPORTED_SYNTAX", "error", 0, 18)]),
        ("2022:2019[dp]", [("UNSUPPORTED_DATE", "error", 0, 13)]),
        ("2020/06/01[dp]", [("UNSUPPORTED_DATE", "error", 0, 14)]),
        ('"last 5 years"[dp]', [("UNSUPPORTED_DATE", "error", 0, 18)]),
        ('"what works?"[ti]', [("SPECIAL_CHARACTER", "warning", 0, 17)]),
        ('"?"[ti]', [("MISSING_TERM", "error", 0, 7)]),
        ("asth\u200b\u200bma[ti]", [("INVALID_CHARACTER", "error", 4, 6)]),
    ],
)
def test_findings_have_stable_codes_and_positions(
    query: str, expected: list[tuple[str, str, int, int]]
) -> None:
    report = check_search_strategy(query)
    assert [(f.code, f.severity, f.start, f.end) for f in report.findings] == expected
    has_error = any(severity == "error" for _, severity, _, _ in expected)
    assert report.ok is not has_error
    assert (report.pubmed is None) is has_error
    assert (report.translations == []) is has_error


@pytest.mark.parametrize(
    ("query", "wos", "scopus"),
    [
        ("asthma[ti]", 'TI=("asthma")', 'TITLE("asthma")'),
        ("Wheez*[ti]", "TI=(Wheez*)", "TITLE(Wheez*)"),
        (
            '"breast feed*"[tiab]',
            '(TI=("breast feed*") OR AB=("breast feed*") OR AK=("breast feed*"))',
            '(TITLE-ABS("breast feed*") OR AUTHKEY("breast feed*"))',
        ),
        ("kidney graft[ti]", 'TI=("kidney graft")', 'TITLE("kidney graft")'),
        ("asthma[tw]", 'TS=("asthma")', 'TITLE-ABS-KEY("asthma")'),
        ('"what works?"[ti]', 'TI=("what works")', 'TITLE("what works")'),
        ("a[ti] NOT b[ti]", 'TI=("a") NOT TI=("b")', 'TITLE("a") AND NOT TITLE("b")'),
        ("smith[au]", "AU=(smith)", "AUTHLASTNAME(smith)"),
        ("o'brien j[au]", "AU=(o'brien j*)", "AUTHOR-NAME(o'brien, j)"),
        ('"smith j"[au]', 'AU=("smith j")', None),
        ("smith ja[au]", "AU=(smith ja*)", None),
        ("smith j jr[au]", None, None),
        ("Smith J A[au]", None, None),
        ("Smith, John A[au]", None, None),
        ("Smith John A[au]", None, None),
        ("J Li[au]", None, None),
        ("Smith, J[au]", "AU=(Smith J*)", "AUTHOR-NAME(Smith, J)"),
        ("van der berg a[au]", None, None),
        ("van der Berg, A[au]", "AU=(van der Berg A*)", "AUTHOR-NAME(van der Berg, A)"),
        ("Near[au]", 'AU=("Near")', "AUTHLASTNAME(Near)"),
        ("Same j[au]", 'AU=("Same" j*)', "AUTHOR-NAME(Same, j)"),
        ("Or, J[au]", 'AU=("Or" J*)', None),
        ("\u674e, x[au]", None, "AUTHOR-NAME(\u674e, x)"),
        ("\u5fc3\u810f\u75be\u75c5*[ti]", None, "TITLE(\u5fc3\u810f\u75be\u75c5*)"),
        (
            "\u5fc3\u810f\u75be\u75c5[ti]",
            'TI=("\u5fc3\u810f\u75be\u75c5")',
            'TITLE("\u5fc3\u810f\u75be\u75c5")',
        ),
        ("na\u00efve*[ti]", "TI=(na\u00efve*)", "TITLE(na\u00efve*)"),
        ("2020[dp]", None, "PUBYEAR = 2020"),
        ("a[ti] OR 2020[dp]", None, 'TITLE("a") OR PUBYEAR = 2020'),
        ("2020[dp] NOT 2021[dp]", None, "PUBYEAR = 2020 AND NOT PUBYEAR = 2021"),
        ("2020[dp] NOT a[ti]", 'PY=(2020) NOT TI=("a")', 'PUBYEAR = 2020 AND NOT TITLE("a")'),
        ("a[ti] AND 2020[dp]", 'TI=("a") AND PY=(2020)', 'TITLE("a") AND PUBYEAR = 2020'),
        (
            "a[ti] AND 2019 : 2022[dp]",
            'TI=("a") AND PY=(2019-2022)',
            'TITLE("a") AND (PUBYEAR > 2018 AND PUBYEAR < 2023)',
        ),
        ("a[ti] AND 2019:3000[dp]", None, 'TITLE("a") AND PUBYEAR > 2018'),
        ('"lung ca*"[ti]', None, None),
        ("asthma[mh]", None, None),
        ("asthma[majr]", None, None),
        ("review[pt]", None, None),
        ("asthma[all]", None, None),
        ("asthma", None, None),
    ],
)
def test_field_mapping(query: str, wos: str | None, scopus: str | None) -> None:
    report = check_search_strategy(query)
    assert [translation.query for translation in report.translations] == [wos, scopus]


def test_untranslatable_terms_stay_visible_and_block_the_query() -> None:
    query = '"Asthma"[Mesh] OR wheez*[tiab] OR review[pt]'
    report = check_search_strategy(query)
    assert report.ok
    for translation in report.translations:
        assert not translation.ready and translation.query is None
        assert '<<MANUAL 1: "Asthma"[mh]>> OR ' in translation.draft
        assert translation.draft.endswith(" OR <<MANUAL 2: review[pt]>>")
        assert [(n.number, n.code, n.start, n.end) for n in translation.notes] == [
            (1, "MESH_NO_EQUIVALENT", 0, 14),
            (2, "FIELD_NO_EQUIVALENT", 34, 44),
        ]


def test_approximations_and_checks_are_reported() -> None:
    codes = [
        [(note.code, note.kind) for note in translation.notes]
        for translation in check_search_strategy("asthma[tw] OR 2020[dp]").translations
    ]
    assert codes == [
        [
            ("FIELD_DIFFERS", "approximate"),
            ("YEAR_NOT_COMBINED", "manual"),
        ],
        [("FIELD_DIFFERS", "approximate"), ("YEAR_MEANING", "check")],
    ]


@pytest.mark.parametrize(
    ("query", "code"),
    [
        ("(" * MAX_QUERY_CHARACTERS, "NESTING_TOO_DEEP"),
        ("(" * 5_000 + "a[ti]" + ")" * 5_000, "NESTING_TOO_DEEP"),
        ("a[ti] OR b[ti] AND " * 1_000 + "c[ti]", "NESTING_TOO_DEEP"),
        ("a[ti] NOT " * 1_500 + "c[ti]", "NESTING_TOO_DEEP"),
        ("a" * (MAX_QUERY_CHARACTERS + 1), "QUERY_TOO_LONG"),
        (")" * MAX_QUERY_CHARACTERS, "UNBALANCED_PARENTHESES"),
        ("[" * MAX_QUERY_CHARACTERS, "UNBALANCED_BRACKETS"),
    ],
)
def test_adversarial_queries_end_in_a_finding(query: str, code: str) -> None:
    report = check_search_strategy(query)
    assert not report.ok
    assert code in {finding.code for finding in report.findings}
    assert len(report.findings) <= MAX_FINDINGS


def test_long_flat_queries_and_the_deepest_allowed_nesting_work() -> None:
    flat = " OR ".join(f"w{number}[ti]" for number in range(1_500))
    assert check_search_strategy(flat).pubmed == flat
    nested = "a[ti]"
    for _ in range(MAX_DEPTH - 2):
        nested = f"b[ti] AND (c[ti] OR ({nested}))" if len(nested) % 2 else f"b[ti] OR ({nested})"
        tree, findings = parse_pubmed(nested)
        if tree is None:
            assert [f.code for f in findings] == ["NESTING_TOO_DEEP"]
            break
        assert parse_pubmed(to_pubmed(tree))[0] == tree


def test_omitted_findings_never_hide_an_error() -> None:
    query = "a " * 300 + '"b"' * 400 + " ast*[ti]"
    report = check_search_strategy(query)
    assert not report.ok
    assert len(report.findings) == MAX_FINDINGS and report.findings_omitted > 0
    assert any(finding.code == "TRUNCATION_TOO_SHORT" for finding in report.findings)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(Settings(_env_file=None, database_path=tmp_path / "api.db")))


def test_endpoint_returns_the_report_without_storing_or_logging_the_query(
    client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    before = (tmp_path / "api.db").read_bytes()
    with caplog.at_level(logging.DEBUG):
        good = client.post("/search-strategy/check", json={"query": "secretterm[ti]"})
        bad = client.post("/search-strategy/check", json={"query": "secretterm[ti] AND"})
    assert good.status_code == bad.status_code == 200
    assert good.headers["cache-control"] == "no-store"
    assert good.json() == json.loads(check_search_strategy("secretterm[ti]").model_dump_json())
    assert good.json()["translations"][0]["query"] == 'TI=("secretterm")'
    assert bad.json()["ok"] is False and bad.json()["translations"] == []
    assert "secretterm" not in caplog.text
    assert (tmp_path / "api.db").read_bytes() == before


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (b'{"query": ""}', 422, "invalid_search_strategy_request"),
        (b'{"query": "a[ti]", "secretterm": 1}', 422, "invalid_search_strategy_request"),
        (b'{"query": "secretterm \\ud800"}', 422, "invalid_search_strategy_request"),
        (b'["secretterm"', 422, "invalid_search_strategy_request"),
        (b"[" * 200_000, 422, "invalid_search_strategy_request"),
        (
            json.dumps({"query": "a" * (MAX_QUERY_CHARACTERS + 1)}).encode(),
            422,
            "invalid_search_strategy_request",
        ),
        (b'{"query": "' + b"a" * MAX_BODY_BYTES + b'"}', 413, "search_strategy_too_large"),
    ],
)
def test_endpoint_refuses_bad_bodies_without_echoing_them(
    client: TestClient, body: bytes, status: int, code: str
) -> None:
    response = client.post(
        "/search-strategy/check", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    assert "secretterm" not in response.text and len(response.content) < 500


def test_command_exit_codes_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["asthma[mh] OR wheez*[tiab]"])
    text = capsys.readouterr().out
    assert "PubMed query: 0 errors, 0 warnings" in text
    assert "Web of Science (NOT READY, 1 manual decision)" in text
    assert "manual 1 MESH_NO_EQUIVALENT: asthma[mh]" in text

    path = tmp_path / "query.txt"
    path.write_text("asthma[ti]\nAND adult[ti]\n", encoding="utf-8-sig")
    main(["--file", str(path), "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    assert report["pubmed"] == "asthma[ti] AND adult[ti]"

    with pytest.raises(SystemExit) as lint_error:
        main(["asth\udcffma[ti] AND"])
    assert lint_error.value.code == 1
    assert "error INVALID_CHARACTER at 4-5: ?" in capsys.readouterr().out

    for arguments in ([], ["a[ti]", "--file", str(path)], ["--file", str(tmp_path / "none")]):
        with pytest.raises(SystemExit) as usage_error:
            main(arguments)
        assert usage_error.value.code == 2


def test_command_reads_no_more_of_a_file_than_it_can_accept(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A large file or an endless stream such as /dev/zero must not fill the memory."""

    class Endless(io.StringIO):
        def read(self, size: int | None = -1) -> str:
            assert size is not None and 0 < size <= 100_000, "unbounded read"
            return "a" * size

    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: Endless())
    with pytest.raises(SystemExit) as error:
        main(["--file", "query.txt"])

    assert error.value.code == 1
    assert "error QUERY_TOO_LONG" in capsys.readouterr().out


def _terms(node: Node) -> list[Term]:
    return [node] if isinstance(node, Term) else [t for item in node.items for t in _terms(item)]


def test_every_term_reaches_every_output() -> None:
    query = 'xaa[mh] OR xbb[tiab] AND xcc[pt] NOT ("xdd xee*"[tw] OR xff g[au]) AND xhh[all] xii'
    tree, _ = parse_pubmed(query)
    assert tree is not None and len(_terms(tree)) == 7
    report = check_search_strategy(query)
    for output in (report.pubmed, *(t.draft for t in report.translations)):
        assert output is not None
        assert re.findall(r"x\w\w", output)[0] == "xaa"
        assert set(re.findall(r"x\w\w", output)) == set(re.findall(r"x\w\w", query))

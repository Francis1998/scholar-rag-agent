"""Reference-library parsers: every supported export, malformed input and fixed bounds."""

import csv
import json
import tracemalloc
from pathlib import Path

import pytest

from ingestion import reference_files
from ingestion.reference_files import (
    ReferenceFileError,
    detect_format,
    normalize_doi,
    normalize_pmid,
    parse_reference_file,
    title_key,
)

FIXTURES = Path(__file__).parent / "fixtures" / "references"
TITLE = "Caffeine timing and sleep onset in adolescents: a randomised crossover trial"
DOI = "10.5555/sleep.2021.001"

# file, format, record (index, line) list, skipped (index, line, reason) list
CASES = [
    ("search.ris", "ris", [(1, 4), (3, 30)],
     [(2, 26, "missing_title"), (4, 39, "unterminated_record")]),
    ("pubmed.nbib", "medline", [(1, 1)],
     [(2, 23, "malformed_line"), (3, 29, "missing_title")]),
    ("library.json", "csl_json", [(1, None), (2, None)],
     [(3, None, "not_an_object"), (4, None, "missing_title")]),
    ("asreview.csv", "csv", [(1, 2), (2, 4)],
     [(3, 5, "missing_title"), (4, 6, "column_count_mismatch")]),
    ("wos.tsv", "tsv", [(1, 2), (2, 3)], []),
]  # fmt: skip
# A full-record Web of Science tab-delimited header: two-character field tags, PT first.
WOS_TAGS = (
    "PT", "AU", "BA", "BE", "GP", "AF", "BF", "CA", "TI", "SO", "SE", "BS", "LA", "DT", "CT",
    "CY", "CL", "SP", "HO", "DE", "ID", "AB", "C1", "C3", "RP", "EM", "RI", "OI", "FU", "FP",
    "FX", "CR", "NR", "TC", "Z9", "U1", "U2", "PU", "PI", "PA", "SN", "EI", "BN", "J9", "JI",
    "PD", "PY", "VL", "IS", "PN", "SU", "SI", "MA", "BP", "EP", "AR", "DI", "DL", "D2", "EA",
    "PG", "WC", "WE", "SC", "GA", "PM", "OA", "HC", "HP", "DA", "UT",
)  # fmt: skip
# Web of Science never quotes a cell, so quotation marks anywhere in a cell are text.
QUOTED_WOS = (
    {
        "PT": "J",
        "AU": "Okafor, C; Lund, E",
        "AF": "Okafor, Chinwe; Lund, Erik",
        "TI": '"Just one more coffee": caffeine use and sleep in night-shift nurses',
        "SO": "JOURNAL OF SYNTHETIC SLEEP RESEARCH",
        "AB": '"Lifeline" was how nurses described caffeine on night shifts.',
        "PY": "2022",
        "DI": "10.5555/sleep.2022.014",
        "UT": "WOS:000000000000014",
    },
    {
        "PT": "J",
        "AF": "Roe, Rachel",
        "TI": 'Shift work and "social jet lag" in hospital nurses',
        "DE": 'circadian rhythm; "social jet lag"',
        "AB": '"',
        "PY": "2016",
        "UT": "WOS:000000000000015",
    },
    {
        "PT": "J",
        "AF": "Lee, Kim",
        "TI": '"Unbalanced opening quote in a night-shift sleep survey',
        "PY": "2017",
        "PM": "28000001",
        "UT": "WOS:000000000000016",
    },
)


def wos_export(*records: dict[str, str], newline: str = "\n", trailing_tab: bool = True) -> bytes:
    """Web of Science layout: unquoted cells, one line per record, data rows end with a tab."""
    end = ("\t" if trailing_tab else "") + newline
    lines = ["\t".join(WOS_TAGS) + newline]
    lines += ["\t".join(record.get(tag, "") for tag in WOS_TAGS) + end for record in records]
    return "".join(lines).encode()


def parse(
    name: str, content: bytes | None = None, **options: str
) -> reference_files.ParsedReferenceFile:
    data = (FIXTURES / name).read_bytes() if content is None else content
    return parse_reference_file(data, file_name=name, **options)  # type: ignore[arg-type]


@pytest.mark.parametrize(("name", "kind", "records", "skipped"), CASES)
def test_each_export_format_parses_records_and_reports_skips_with_lines(
    name: str,
    kind: str,
    records: list[tuple[int, int | None]],
    skipped: list[tuple[int, int | None, str]],
) -> None:
    parsed = parse(name)
    assert parsed.format == kind and parsed.format_detected
    assert [(record.record_index, record.line) for record in parsed.records] == records
    assert [(item.record_index, item.line, item.reason) for item in parsed.skipped] == skipped
    first = parsed.records[0]
    assert first.title.rstrip(".") == TITLE
    assert (first.doi, first.year) == (DOI, "2021")
    assert len(first.authors) == 2 and first.authors[0].startswith("Garcia, Mar")
    assert parsed.byte_count == len((FIXTURES / name).read_bytes())


@pytest.mark.parametrize(("name", "kind"), [(case[0], case[1]) for case in CASES])
def test_bom_and_crlf_exports_parse_identically(name: str, kind: str) -> None:
    original = (FIXTURES / name).read_bytes()
    windows = b"\xef\xbb\xbf" + original.replace(b"\n", b"\r\n")
    baseline, variant = parse(name), parse(name, windows)
    assert variant.format == kind
    assert variant.records == baseline.records and variant.skipped == baseline.skipped
    assert variant.sha256 != baseline.sha256


def test_excel_unicode_text_utf16_is_decoded() -> None:
    content = (FIXTURES / "wos.tsv").read_text(encoding="utf-8").encode("utf-16")
    assert parse("wos.tsv", content).records == parse("wos.tsv").records


def test_ris_maps_repeated_tags_continuations_unicode_and_identifiers() -> None:
    first, chapter = parse("search.ris").records
    assert first.title == TITLE
    assert first.authors == ("Garcia, María José", "Østergaard, Søren")
    assert (
        first.abstract
        == "Background: evening caffeine delays sleep.\nMethods: 40 adolescents, crossover."
    )
    assert first.keywords == ("caffeine", "sleep onset")
    assert (first.journal, first.volume, first.issue, first.pages) == (
        "Journal of Synthetic Sleep Research",
        "12",
        "3",
        "101-109",
    )
    assert first.pmid == "33445566" and first.publication_type == "JOUR"
    assert ("DO", "https://doi.org/10.5555/SLEEP.2021.001") in first.original_ids
    assert ("AN", "33445566") in first.original_ids
    assert chapter.title == "睡眠と記憶の統合に関する総説" and chapter.authors == ("山田, 太郎",)
    assert chapter.url == "https://example.org/chapter/7" and chapter.year == "2019"
    assert (first.label, chapter.label) == ("included", "excluded")


def test_ris_new_type_tag_before_end_reports_the_open_record() -> None:
    content = b"TY  - JOUR\nTI  - First title here\nTY  - JOUR\nTI  - Second title here\nER  -\n"
    parsed = parse("x.ris", content)
    assert [(item.record_index, item.line, item.reason) for item in parsed.skipped] == [
        (1, 1, "unterminated_record")
    ]
    assert [(record.record_index, record.title) for record in parsed.records] == [
        (2, "Second title here")
    ]


def test_medline_tags_without_a_value_do_not_break_the_record() -> None:
    parsed = parse("x.nbib", b"PMID- 7\nTI  - A title before an empty tag\nAB  -\nDP  - 2001\n")
    assert not parsed.skipped and parsed.records[0].year == "2001"


def test_medline_blank_full_author_tags_only_fall_back_when_all_are_empty() -> None:
    content = (
        b"PMID- 7\nTI  - Sleep timing\nFAU -\nAU  - Lee K\nAU  - Roe R\n"
        b"PMID- 8\nTI  - Sleep duration\nFAU -\nFAU - Lee, Kai\nAU  - Lee K\n"
    )
    parsed = parse("x.nbib", content)
    assert [record.authors for record in parsed.records] == [("Lee K", "Roe R"), ("Lee, Kai",)]


def test_medline_uses_full_authors_doi_lid_terms_and_types() -> None:
    record = parse("pubmed.nbib").records[0]
    assert record.title.endswith("crossover trial.")
    assert (
        record.abstract
        == "Background: evening caffeine delays sleep. Methods: 40 adolescents, crossover."
    )
    assert record.authors == ("Garcia, Maria Jose", "Ostergaard, Soren")
    assert record.keywords == ("Caffeine/*administration & dosage", "sleep onset")
    assert record.publication_type == "Journal Article; Randomized Controlled Trial"
    assert record.journal == "Journal of Synthetic Sleep Research"
    assert ("AID", "S1234-5678(21)00001-2 [pii]") in record.original_ids


@pytest.mark.parametrize(
    ("data", "titles"),
    [
        ({"items": [{"title": "Items wrapper title"}]}, ["Items wrapper title"]),
        ({"ITEM-1": {"title": "Keyed object title"}}, ["Keyed object title"]),
        ({"title": "Single item title", "type": "book"}, ["Single item title"]),
    ],
)
def test_csl_json_accepts_array_items_keyed_and_single_objects(
    data: object, titles: list[str]
) -> None:
    parsed = parse("x.json", json.dumps(data).encode())
    assert [record.title for record in parsed.records] == titles


def test_csl_json_people_dates_numbers_and_keywords() -> None:
    first, report = parse("library.json").records
    assert first.volume == "12" and first.pages == "101-109"
    assert ("id", "http://zotero.org/users/1/items/ABCD1234") in first.original_ids
    assert report.authors == ("Synthetic Sleep Consortium",) and report.year == "2018"
    assert report.keywords == ("sleep hygiene", "shift work") and report.url.endswith("/2")


@pytest.mark.parametrize(
    ("header", "row"),
    [
        (
            "primary_title;Abstract Note;Author Names;publication_year\n",
            "Sleep and mood in nurses;Text;Roe, R;2015\n",
        ),
        ("TITLE,ABSTRACT,AUTHORS,PY\n", 'Sleep and mood in nurses,Text,"Roe, R",2015\n'),
    ],
)
def test_csv_headers_are_case_insensitive_aliases_with_detected_delimiter(
    header: str, row: str
) -> None:
    record = parse("x.csv", (header + row).encode()).records[0]
    assert (record.title, record.abstract, record.authors, record.year) == (
        "Sleep and mood in nurses",
        "Text",
        ("Roe, R",),
        "2015",
    )


def test_csv_reports_label_columns_and_multiline_cells() -> None:
    first, second = parse("asreview.csv").records
    assert "\n" not in first.title and first.abstract.count("\n") == 1
    assert (first.label, second.label) == ("included", "excluded")


def test_tab_delimited_rows_ignore_only_empty_cells_beyond_the_header() -> None:
    # Web of Science ends every data row, but not its header, with a tab.
    content = (
        b"PT\tAU\tTI\tPY\tDI\tUT\n"
        b"J\tRoe, R\tSleep and mood in hospital nurses\t2015\t10.5555/roe.2015\tWOS:1\t\n"
        b"J\tDoe, J\tShift work and sleep in nurses\t2016\t\tWOS:2\t \t\n"
        b"J\tLee, K\tNight shifts and sleep debt\t2017\t\tWOS:3\tstray\n"
    )
    parsed = parse("savedrecs.txt", content)
    assert parsed.format == "tsv"
    assert [(record.title, record.year, record.doi) for record in parsed.records] == [
        ("Sleep and mood in hospital nurses", "2015", "10.5555/roe.2015"),
        ("Shift work and sleep in nurses", "2016", ""),
    ]
    assert [(item.record_index, item.line, item.reason) for item in parsed.skipped] == [
        (3, 4, "column_count_mismatch")
    ]
    # Comma-separated rows stay strict: an unquoted comma also adds a trailing field.
    table = parse("x.csv", b"title,year\nSleep and mood in hospital nurses,2015,\n")
    assert [item.reason for item in table.skipped] == ["column_count_mismatch"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("trailing_tab", [True, False])
def test_web_of_science_quotation_marks_are_text(newline: str, trailing_tab: bool) -> None:
    content = wos_export(*QUOTED_WOS, newline=newline, trailing_tab=trailing_tab)
    parsed = parse("savedrecs.txt", content)
    assert parsed.format == "tsv" and parsed.skipped == ()
    assert [(record.line, record.title) for record in parsed.records] == [
        (2, QUOTED_WOS[0]["TI"]),
        (3, QUOTED_WOS[1]["TI"]),
        (4, QUOTED_WOS[2]["TI"]),
    ]
    first, second, third = parsed.records
    assert first.abstract == QUOTED_WOS[0]["AB"]
    assert (first.authors, first.year, first.doi) == (
        ("Okafor, Chinwe", "Lund, Erik"),
        "2022",
        "10.5555/sleep.2022.014",
    )
    assert second.abstract == '"' and second.keywords == ("circadian rhythm", '"social jet lag"')
    assert (third.authors, third.year, third.pmid) == (("Lee, Kim",), "2017", "28000001")


def test_spreadsheet_quoted_web_of_science_cells_are_unwrapped() -> None:
    # A spreadsheet re-save wraps cells holding commas or quotes and doubles inner quotes.
    record = {
        "PT": "J",
        "AF": '"Okafor, Chinwe; Lund, Erik"',
        "TI": '"""Just one more coffee"": caffeine, sleep and night shifts"',
        "AB": '"Nurses said ""lifeline"""',
        "PY": "2022",
    }
    (only,) = parse("savedrecs.txt", wos_export(record, trailing_tab=False)).records
    assert only.title == '"Just one more coffee": caffeine, sleep and night shifts'
    assert (only.authors, only.abstract) == (
        ("Okafor, Chinwe", "Lund, Erik"),
        'Nurses said "lifeline"',
    )


def test_web_of_science_field_size_limit_applies_to_unwrapped_cells() -> None:
    # As for quoted CSV fields, wrapping and doubled quotes do not count toward the limit.
    limit = csv.field_size_limit()
    content = b'PT\tTI\tCR\nJ\tA review with many cited references\t"' + b"r" * limit + b'"\n'
    (only,) = parse("savedrecs.txt", content).records
    assert only.title == "A review with many cited references"
    with pytest.raises(ReferenceFileError) as raised:
        parse("savedrecs.txt", content.replace(b'r"', b'rr"'))
    assert raised.value.code == "invalid_reference_file"


def test_web_of_science_rows_never_span_lines_or_merge_cells() -> None:
    # Web of Science writes no tab or line break inside a cell; an edited file's row is
    # split there and reported instead of swallowing the records after it.
    content = wos_export(
        {"PT": "J", "TI": '"Caffeine and\nsleep in nurses"', "UT": "WOS:1"},
        {
            "PT": "J",
            "TI": "Night shifts and sleep debt",
            "AB": '"Background\tMethods"',
            "UT": "WOS:2",
        },
        {"PT": "J", "TI": "Light exposure before bed and melatonin", "UT": "WOS:3"},
    )
    parsed = parse("savedrecs.txt", content)
    assert [(item.record_index, item.line, item.reason) for item in parsed.skipped] == [
        (1, 2, "column_count_mismatch"),
        (2, 3, "column_count_mismatch"),
        (3, 4, "column_count_mismatch"),
    ]
    assert [(record.record_index, record.line) for record in parsed.records] == [(4, 5)]


def test_web_of_science_split_quoted_cells_are_reported_even_when_the_count_fits() -> None:
    # Empty final columns (and the trailing tab) let a split row pass the field count.
    content = (
        b"PT\tTI\tAB\tPY\tPM\n"
        b'J\tNight shifts and sleep debt\t"Background\tMethods"\t2022\t\n'
        b'J\tShift work and sleep in nurses\t"Background\tMethods"\t2016\t\t\n'
        b'J\t"Caffeine and\nsleep in nurses"\tBackground.\t2017\t\t\n'
        b"J\tLight exposure before bed and melatonin\t\t2018\t\t\n"
    )
    parsed = parse("savedrecs.txt", content)
    assert [(item.record_index, item.line, item.reason) for item in parsed.skipped] == [
        (1, 2, "column_count_mismatch"),
        (2, 3, "column_count_mismatch"),
        (3, 4, "column_count_mismatch"),
        (4, 5, "column_count_mismatch"),
    ]
    assert "lines 4-5" in parsed.skipped[2].message
    assert [(record.line, record.title, record.pmid) for record in parsed.records] == [
        (6, "Light exposure before bed and melatonin", "")
    ]


def test_web_of_science_overlapping_quote_spans_are_all_reported() -> None:
    # The quotation mark opening line 3's cell also closes a span from line 2's lone one.
    content = (
        b"PT\tTI\tAB\tPY\tPM\n"
        b'J\tFirst valid title\t"\t2020\t\n'
        b'J\t"\nsleep in nurses"\tBackground.\t2017\t\t\n'
        b"J\tLight exposure before bed and melatonin\t\t2018\t\t\n"
    )
    parsed = parse("savedrecs.txt", content)
    assert [(item.line, item.reason) for item in parsed.skipped] == [
        (2, "column_count_mismatch"),
        (3, "column_count_mismatch"),
        (4, "column_count_mismatch"),
    ]
    message = parsed.skipped[0].message
    assert message.startswith("Quotation marks on lines 2-4") and "re-export" in message
    assert [record.line for record in parsed.records] == [5]


def test_web_of_science_quote_scanning_memory_stays_bounded() -> None:
    # A 2 MiB cell of doubled quotation marks must not build a regex backtracking stack.
    cell = b'"' + b'""' * (reference_files.MAX_FILE_BYTES // 2 - 64) + b'"'
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    try:
        with pytest.raises(ReferenceFileError) as raised:
            parse("savedrecs.txt", b"PT\tTI\tAB\nJ\tTitle here\t" + cell + b"\n")
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()
    assert raised.value.code == "invalid_reference_file"
    assert peak < 48 * 2**20


def test_other_tab_delimited_files_keep_quoted_cells() -> None:
    content = (
        b"title\tabstract\tauthors\tincluded\n"
        b'"""Just one more coffee"": caffeine and sleep"\t"First line\nsecond\tline"\t'
        b'"Okafor, C; Lund, E"\t1\n'
    )
    (record,) = parse("asreview.tsv", content).records
    assert record.title == '"Just one more coffee": caffeine and sleep'
    assert (record.abstract, record.authors, record.label) == (
        "First line\nsecond line",
        ("Okafor, C", "Lund, E"),
        "included",
    )


@pytest.mark.parametrize(
    ("name", "content", "chosen", "code"),
    [
        ("x.csv", b"x,y\n1,2\n", "auto", "reference_columns_invalid"),
        ("x.csv", b"title,Title\na,b\n", "auto", "reference_columns_invalid"),
        ("x.csv", b'title,abstract\n"unclosed,quote\n', "auto", "invalid_reference_file"),
        ("x.tsv", b'title\tabstract\n"unclosed\tquote\n', "auto", "invalid_reference_file"),
        ("x.json", b"[1, 2", "auto", "invalid_reference_file"),
        ("x.json", b'[{"volume": ' + b"9" * 5000 + b"}]", "auto", "invalid_reference_file"),
        ("x.tsv", b"\xff\xfeA\x00\x00\xd8", "auto", "reference_file_not_utf8"),
        ("x.csv", b"caf\xe9", "auto", "reference_file_not_utf8"),
        ("x.ris", b"no tagged lines here\n", "ris", "reference_file_empty"),
        ("x.txt", b"just some prose", "auto", "reference_format_unknown"),
        ("x.csv", b"title\n", "auto", "reference_file_empty"),
    ],
)
def test_unreadable_files_fail_as_a_whole_without_echoing_content(
    name: str, content: bytes, chosen: str, code: str
) -> None:
    with pytest.raises(ReferenceFileError) as raised:
        parse(name, content, format=chosen)
    assert raised.value.code == code and raised.value.status_code == 422
    assert "unclosed" not in str(raised.value) and "prose" not in str(raised.value)


def test_files_and_record_counts_above_bounds_are_413(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ReferenceFileError) as raised:
        parse("big.ris", b"x" * (reference_files.MAX_FILE_BYTES + 1))
    assert (raised.value.code, raised.value.status_code) == ("reference_file_too_large", 413)
    monkeypatch.setattr(reference_files, "MAX_RECORDS_PER_FILE", 2)
    content = b"".join(b"TY  - JOUR\nTI  - Title number %d here\nER  -\n" % n for n in range(3))
    with pytest.raises(ReferenceFileError) as raised:
        parse("many.ris", content)
    assert (raised.value.code, raised.value.status_code) == ("reference_file_too_many_records", 413)


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ([b"TI  - " + b"t" * 513], "field_too_long"),
        ([b"TI  - Fine title here", b"AB  - " + b"a" * 20_001], "field_too_long"),
        ([b"TI  - Fine title"] + [b"AU  - Author %d" % n for n in range(101)], "too_many_values"),
        ([b"TI  - Fine title here", b"AU  - " + b"n" * 201], "field_too_long"),
        ([b"TI  - Bell \x07 in the title"], "control_characters"),
        ([b"TI  - Null \x00 byte"], "control_characters"),
    ],
)  # fmt: skip
def test_oversized_or_unsafe_records_are_skipped_never_clipped(
    lines: list[bytes], reason: str
) -> None:
    content = b"\n".join(
        [b"TY  - JOUR", *lines, b"ER  -", b"TY  - JOUR", b"TI  - Kept title", b"ER  -"]
    )
    parsed = parse("x.ris", content)
    assert [(item.record_index, item.reason) for item in parsed.skipped] == [(1, reason)]
    assert [record.title for record in parsed.records] == ["Kept title"]


def test_csl_json_lone_surrogates_are_skipped() -> None:
    parsed = parse("x.json", b'[{"title": "Broken \\ud800 title"}, {"title": "Fine title"}]')
    assert [item.reason for item in parsed.skipped] == ["control_characters"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.1000/ABC", "10.1000/abc"),
        ("https://doi.org/10.1000/ABC", "10.1000/abc"),
        ("http://dx.doi.org/10.1000/abc.", "10.1000/abc"),
        ("DOI: 10.1000/abc", "10.1000/abc"),
        ("doi 10.1000/abc", "10.1000/abc"),
        ("  HTTPS://DOI.ORG/10.1000/abc  ", "10.1000/abc"),
        ("10.1/too-short-prefix", ""),
        ("not a doi", ""),
        ("", ""),
    ],
)
def test_doi_normalization(value: str, expected: str) -> None:
    assert normalize_doi(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("33445566", "33445566"),
        ("PMID: 00123", "123"),
        ("pubmed 42", "42"),
        ("0", ""),
        ("12a", ""),
        ("1234567890", ""),
    ],
)
def test_pmid_normalization(value: str, expected: str) -> None:
    assert normalize_pmid(value) == expected


def test_title_key_ignores_case_accents_punctuation_but_not_short_titles() -> None:
    assert title_key("Café  intake, and SLEEP: a trial.") == title_key(
        "cafe intake and sleep a trial"
    )
    assert title_key("Editorial") == title_key("Erratum: x") == ""


def test_format_detection_prefers_content_then_extension() -> None:
    assert detect_format("\n\nTY  - JOUR\n", "export.txt") == "ris"
    assert detect_format("PMID- 1\nTI  - x\n", "pubmed.txt") == "medline"
    assert detect_format(" [ ]", "x.csv") == "csl_json"
    assert detect_format("title\tabstract\n", "x.txt") == "tsv"
    assert detect_format("title\n", "x.csv") == "csv"
    explicit = parse("x.txt", b"title,abstract\nA title,\n", format="csv")
    assert not explicit.format_detected and explicit.records[0].title == "A title"


@pytest.mark.parametrize("name", ["", "a" * 256, "bad\nname.ris"])
def test_file_names_must_be_bounded_labels(name: str) -> None:
    with pytest.raises(ReferenceFileError) as raised:
        parse_reference_file(b"TY  - JOUR\nTI  - x\nER  -\n", file_name=name)
    assert raised.value.code == "invalid_reference_file_name"

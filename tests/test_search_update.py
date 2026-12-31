"""Search updates: new, returned, missing and changed records, notices, and a safe apply."""

import csv
import io
import json
import random
import re
import sqlite3
from contextlib import closing

import pytest

from ingestion.reference_files import parse_reference_file
from ingestion.reference_import import ImportTarget, UploadedFile, _old_notice_id
from retrieval.models import Document
from storage.paper_collections import CollectionEdit, CollectionError, PaperCollection
from storage.paper_screening import Decision, ScreeningSubmission
from storage.search_update import (
    ComparedPaper,
    SearchUpdateReport,
    compare_search_update,
    export_search_update,
)
from tests.test_corpus_explorer import ExplorerAPI, ExplorerDOM
from tests.test_corpus_explorer import api as api
from tests.test_reference_import import ORIGIN, into, new, ris, rows, seed, service, statuses

CAFFEINE = "Caffeine timing and sleep onset in adolescents"
NAPPING = "Napping and memory consolidation in older adults"
LIGHT = "Blue light exposure and melatonin in shift workers"
MELATONIN = "Melatonin for jet lag in long haul travellers"


def nbib(*records: list[tuple[str, str]]) -> bytes:
    blocks = ["\n".join(f"{tag:<4}- {value}" for tag, value in record) for record in records]
    return ("\n\n".join(blocks) + "\n").encode()


def article(
    pmid: str, title: str, *extra: tuple[str, str], year: str = "2021"
) -> list[tuple[str, str]]:
    return [("PMID", pmid), ("TI", title), ("DP", year), ("PT", "Journal Article"), *extra]


FIRST_SEARCH = nbib(
    article("11", CAFFEINE, ("LID", "10.5555/caffeine [doi]")),
    article("12", NAPPING, year="2020"),
    article("13", LIGHT, year="2019"),
)


def imported(
    api: ExplorerAPI, content: bytes = FIRST_SEARCH, name: str = "2025.nbib"
) -> PaperCollection:
    preview = service(api).preview([UploadedFile(name, content)], new("Sleep review"))
    return service(api).commit(preview.draft_id).collection


def decide(api: ExplorerAPI, collection: PaperCollection, *decisions: Decision) -> None:
    for document_id, decision in zip(collection.document_ids, decisions, strict=False):
        api.container.paper_screening.submit(
            collection.collection_id,
            document_id,
            ScreeningSubmission(
                collection_revision=collection.revision,
                expected_decision_revision=0,
                decision=decision,
                reason=f"Synthetic {decision}",
            ),
        )


def compare(
    api: ExplorerAPI, collection: PaperCollection, *contents: bytes, suffix: str = "nbib"
) -> SearchUpdateReport:
    files = [UploadedFile(f"new-{n}.{suffix}", content) for n, content in enumerate(contents, 1)]
    return compare_search_update(api.container.paper_screening, files, into(collection))


def paper(report: SearchUpdateReport, title: str) -> ComparedPaper:
    (found,) = [item for item in report.papers if item.title == title]
    return found


def notices(item: ComparedPaper) -> list[tuple[str, str, bool, bool]]:
    return [(n.kind, n.field, n.already_recorded, n.from_notice_record) for n in item.notices]


def test_reports_new_known_and_missing_records_with_their_screening_status(
    api: ExplorerAPI,
) -> None:
    collection = imported(api)
    decide(api, collection, "include", "exclude")
    report = compare(
        api,
        collection,
        nbib(
            article("99", MELATONIN, year="2026"),
            article("11", CAFFEINE),
            article("12", NAPPING, year="2020"),
            [("PMID", "77"), ("AB", "A record without a title.")],
        ),
        ris({"TI": MELATONIN, "PY": "2026"}),
    )
    assert [(item.record, item.title) for item in report.new_records] == [((1, 1), MELATONIN)]
    assert report.new_records[0].duplicate_records == ((2, 1),)
    assert [(item.title, item.outcome, item.status) for item in report.papers] == [
        (CAFFEINE, "returned", "include"),
        (NAPPING, "returned", "exclude"),
        (LIGHT, "not_returned", "unscreened"),
    ]
    assert [item.records for item in report.papers] == [((1, 2),), ((1, 3),), ()]
    assert paper(report, LIGHT).import_file == "2025.nbib"
    assert not any(item.changes or item.notices for item in report.papers)
    (earlier,) = report.earlier_files
    assert (earlier.papers, earlier.returned, earlier.not_returned) == (3, 2, 1)
    counts = report.prisma_updated_review
    assert counts.previous_version is not None
    assert counts.previous_version.model_dump() == {
        "papers": 3,
        "included": 1,
        "included_stale": 0,
        "excluded": 1,
        "undecided": 1,
        "unknown": 0,
    }
    assert (
        counts.records_identified
        == 5
        == (
            counts.records_already_in_collection
            + counts.duplicates_in_export
            + counts.records_removed_for_other_reasons
            + counts.records_to_screen
        )
    )
    assert (counts.records_to_screen, counts.duplicates_in_export) == (1, 1)


def test_comparison_writes_nothing_and_apply_adds_only_the_new_records(api: ExplorerAPI) -> None:
    collection = imported(api)
    decide(api, collection, "include", "exclude")
    decisions = rows(api, "SELECT * FROM paper_screening_decisions ORDER BY document_id")
    history = rows(api, "SELECT * FROM paper_screening_history ORDER BY document_id, revision")
    before = api.path.read_bytes()
    content = nbib(article("11", CAFFEINE), article("99", MELATONIN, year="2026"))
    report = compare(api, collection, content)
    assert api.path.read_bytes() == before
    assert report.can_apply and report.blocking_reason is None

    target = into(collection).model_copy(update={"search_update": True})
    preview = service(api).preview([UploadedFile("new-1.nbib", content)], target)
    assert [item.document_id for item in preview.candidates if item.status == "new"] == [
        item.document_id for item in report.new_records
    ]
    result = service(api).commit(preview.draft_id)
    assert result.record.kind == "search_update"
    assert result.collection.document_ids == (
        *collection.document_ids,
        report.new_records[0].document_id,
    )
    assert rows(api, "SELECT * FROM paper_screening_decisions ORDER BY document_id") == decisions
    assert (
        rows(api, "SELECT * FROM paper_screening_history ORDER BY document_id, revision") == history
    )
    kinds = [record.kind for record in service(api).history(collection.collection_id).imports]
    assert kinds == ["search_update", "import"]

    again = compare(api, result.collection, content)
    assert (again.can_apply, again.blocking_reason) == (False, "nothing_new")
    assert [(item.status, item.last_decision) for item in again.papers] == [
        ("stale", "include"),
        ("stale", "exclude"),
        ("unscreened", None),
        ("unscreened", None),
    ]
    previous = again.prisma_updated_review.previous_version
    assert previous is not None and (previous.included, previous.included_stale) == (1, 1)


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (("PT", "Retracted Publication"), ("retraction", "publication type")),
        (("RIN", "J Synth. 2026;1:2. PMID: 500"), ("retraction", "RIN")),
        (("ECI", "J Synth. 2026;1:3. PMID: 501"), ("expression_of_concern", "ECI")),
        (("PT", "Expression of Concern"), ("expression_of_concern", "publication type")),
    ],
)
def test_a_new_notice_on_an_included_paper_is_reported_first(
    api: ExplorerAPI, extra: tuple[str, str], expected: tuple[str, str]
) -> None:
    collection = imported(api)
    decide(api, collection, "exclude", "include")
    report = compare(
        api,
        collection,
        nbib(
            article("11", CAFFEINE, ("PT", "Retracted Publication")),
            article("12", NAPPING, extra, year="2020"),
        ),
    )
    assert notices(paper(report, NAPPING)) == [(*expected, False, False)]
    assert report.totals.papers_with_new_notices == 2
    assert report.totals.included_papers_with_new_notices == 1
    text = export_search_update(report, "markdown").content.decode()
    assert text.index("Napping and memory") < text.index("Caffeine timing")


def test_a_notice_recorded_at_import_is_not_reported_as_new(api: ExplorerAPI) -> None:
    first = nbib(
        article("11", CAFFEINE, ("PT", "Retracted Publication")),
        article("12", NAPPING, ("ECI", "J Synth. 2024;1:3. PMID: 501")),
    )
    collection = imported(api, first)
    report = compare(api, collection, first)
    assert notices(paper(report, CAFFEINE)) == [("retraction", "publication type", True, False)]
    assert notices(paper(report, NAPPING)) == [("expression_of_concern", "ECI", True, False)]
    assert report.totals.papers_with_new_notices == 0


def test_a_separate_notice_reaches_the_paper_it_names_even_when_that_is_not_returned(
    api: ExplorerAPI,
) -> None:
    collection = imported(api)
    concern = article(
        "601",
        "Expression of concern on a synthetic light study",
        ("PT", "Expression of Concern"),
        ("ECF", "J Synth. 2019;1:9. doi: 10.5555/other. PMID: 13"),
    )
    retraction = article(
        "600",
        f"Retracted: {CAFFEINE}",
        ("PT", "Retraction Notice"),
        ("ROF", "J Synth. 2021;1:1. doi: 10.5555/caffeine."),
    )
    report = compare(api, collection, nbib(retraction, concern))
    assert notices(paper(report, CAFFEINE)) == [("retraction", "ROF", False, True)]
    assert notices(paper(report, LIGHT)) == [("expression_of_concern", "ECF", False, True)]
    assert paper(report, CAFFEINE).outcome == "not_returned"
    assert [item.notices for item in report.new_records] == [(), ()]


def test_a_retraction_reaches_every_member_with_that_doi_and_every_copy_of_a_new_record(
    api: ExplorerAPI,
) -> None:
    seed(api, "copy-a", "An excluded copy of one paper", doi="10.5555/twin")
    seed(api, "copy-b", "The included copy of that paper", doi="https://doi.org/10.5555/TWIN")
    collection = api.container.paper_collections.create(
        name="Twins", document_ids=["copy-a", "copy-b"]
    )
    report = compare(
        api,
        collection,
        ris(
            {"TI": "Retracted: One paper", "DO": "10.5555/twin"},
            {"TI": MELATONIN, "DO": "10.5555/melatonin"},
        ),
        nbib(article("9", MELATONIN, ("LID", "10.5555/melatonin [doi]"), ("RIN", "J. 2026"))),
    )
    assert [notices(item) for item in report.papers] == [
        [("retraction", "title", False, False)],
        [("retraction", "title", False, False)],
    ]
    assert [(item.outcome, item.match_reason, item.records) for item in report.papers] == [
        ("returned", "doi", ((1, 1),)),
        ("possibly_returned", None, ((1, 1),)),
    ]
    assert report.totals.papers_returned == 1
    (added,) = report.new_records
    assert [(item.field, item.record) for item in added.notices] == [("RIN", (2, 1))]


@pytest.mark.parametrize(
    ("suffix", "content", "field"),
    [
        ("ris", ris({"TI": CAFFEINE, "DO": "10.5555/caffeine", "M3": "Retracted Article"}), "M3"),
        (
            "ris",
            ris({"TI": CAFFEINE, "DO": "10.5555/caffeine", "N1": "eng. Retraction in: J. 2026"}),
            "N1",
        ),
        (
            "csv",
            f"Title,DOI,Document Type\n{CAFFEINE},10.5555/caffeine,Retracted\n".encode(),
            "publication type",
        ),
        (
            "tsv",
            (
                f"PT\tTI\tDI\tDT\nJ\t{CAFFEINE}\t10.5555/caffeine\tArticle; Retracted Publication\n"
            ).encode(),
            "DT",
        ),
    ],
)
def test_other_formats_carry_retractions_too(
    api: ExplorerAPI, suffix: str, content: bytes, field: str
) -> None:
    report = compare(api, imported(api), content, suffix=suffix)
    assert notices(paper(report, CAFFEINE)) == [("retraction", field, False, False)]


@pytest.mark.parametrize(
    "title",
    ["Retracted articles in sleep research: a survey", "Retraction of consent in sleep trials"],
)
def test_papers_about_retraction_are_not_flagged(api: ExplorerAPI, title: str) -> None:
    report = compare(api, imported(api), ris({"TI": title, "PY": "2026"}), suffix="ris")
    assert report.new_records[0].notices == ()


def test_only_real_field_changes_are_reported(api: ExplorerAPI) -> None:
    collection = imported(api)
    report = compare(
        api,
        collection,
        nbib(
            article("11", CAFFEINE.upper() + ".", ("PT", "Research Support, N.I.H.")),
            article(
                "12",
                "Napping and memory in older adults",
                ("PT", "Randomized Controlled Trial"),
                ("LID", "10.5555/napping [doi]"),
            ),
        ),
    )
    assert paper(report, CAFFEINE).changes == ()
    assert [(c.field, c.before, c.after) for c in paper(report, NAPPING).changes] == [
        ("title", NAPPING, "Napping and memory in older adults"),
        ("year", "2020", "2021"),
        ("publication_type", "Journal Article", "Journal Article; Randomized Controlled Trial"),
    ]
    # The same paper from a second database still gives the stored values, in another vocabulary.
    second = ris({"TI": NAPPING, "PY": "2020", "AN": "PMID: 12", "DO": "10.5555/x"})
    both = compare(api, collection, nbib(article("12", "Napping in older adults")), second)
    assert paper(both, NAPPING).changes == ()


def test_a_changed_doi_is_reported_when_title_and_year_still_match(api: ExplorerAPI) -> None:
    report = compare(
        api,
        imported(api),
        ris({"TI": CAFFEINE, "PY": "2021", "DO": "10.5555/published"}),
        suffix="ris",
    )
    item = paper(report, CAFFEINE)
    assert item.match_reason == "title_year"
    assert [(c.field, c.before, c.after) for c in item.changes] == [
        ("doi", "10.5555/caffeine", "10.5555/published")
    ]


def test_missing_records_are_reported_only_for_papers_that_an_import_added(
    api: ExplorerAPI,
) -> None:
    collection = imported(api)
    seed(api, "connector", "A paper that a connector added", doi="10.5555/connector")
    collection = api.container.paper_collections.edit(
        collection.collection_id,
        changes=CollectionEdit(
            name=collection.name,
            expected_revision=collection.revision,
            add_document_ids=("connector",),
        ),
    )
    report = compare(api, collection, nbib(article("11", CAFFEINE)))
    assert [item.outcome for item in report.papers] == [
        "returned",
        "not_returned",
        "not_returned",
        "not_from_an_import",
    ]
    assert report.totals.papers_not_returned == 2


def test_capacity_and_targets_are_refused_like_the_import(api: ExplorerAPI) -> None:
    seed_ids = [f"d{n}" for n in range(99)]
    api.container.document_store.add_documents(
        [Document(document_id=i, title=i, text="", source="s", metadata={}) for i in seed_ids], []
    )
    collection = api.container.paper_collections.create(name="Full", document_ids=seed_ids)
    content = nbib(article("1", CAFFEINE), article("2", NAPPING))
    report = compare(api, collection, content)
    assert (report.can_apply, report.blocking_reason) == (False, "capacity_exceeded")
    files = [UploadedFile("a.nbib", content)]
    with pytest.raises(CollectionError, match="existing collection") as refused:
        compare_search_update(api.container.paper_screening, files, new("Another"))
    assert refused.value.code == "invalid_search_update"
    stale = into(collection).model_copy(update={"collection_revision": 7})
    with pytest.raises(CollectionError) as conflict:
        compare_search_update(api.container.paper_screening, files, stale)
    assert conflict.value.code == "collection_revision_conflict"
    with pytest.raises(ValueError, match="existing collection"):
        ImportTarget(new_collection_name="Another", search_update=True)


def test_team_decisions_are_withheld_while_blind_and_final_afterwards(api: ExplorerAPI) -> None:
    collection = imported(api)
    base = f"/collections/{collection.collection_id}"

    def review(reviewer: str, document_id: str, decision: str) -> None:
        response = api.client.put(
            f"{base}/reviewer-screening/{document_id}",
            json={
                "reviewer": reviewer,
                "collection_revision": collection.revision,
                "expected_decision_revision": 0,
                "decision": decision,
                "reason": "Synthetic reason",
            },
        )
        assert response.status_code == 200, response.text

    for reviewer in ("reviewer-a", "reviewer-b"):
        review(reviewer, collection.document_ids[0], "include")
    review("reviewer-a", collection.document_ids[1], "exclude")
    content = nbib(article("11", CAFFEINE, ("PT", "Retracted Publication")))
    blind = compare(api, collection, content)
    assert blind.screening_withheld and blind.prisma_updated_review.previous_version is None
    assert {(item.status, item.last_decision) for item in blind.papers} == {("withheld", None)}
    assert blind.totals.included_papers_with_new_notices is None
    for output, value in (
        ("json", '"include"'),
        ("markdown", "| include |"),
        ("csv", "'include\""),
    ):
        assert value not in export_search_update(blind, output).content.decode()

    unblinded = api.client.put(
        f"{base}/screening-protocol",
        json={
            "blind": False,
            "exclusion_reasons_must_match": False,
            "expected_protocol_revision": 0,
            "changed_by": "lead",
        },
    )
    assert unblinded.status_code == 200, unblinded.text
    final = compare(api, collection, content)
    assert [(item.status, item.last_decision) for item in final.papers] == [
        ("include", "include"),
        ("single_review", None),
        ("unscreened", None),
    ]
    for output, value in (
        ("json", '"include"'),
        ("markdown", "| include |"),
        ("csv", "'include\""),
    ):
        assert value in export_search_update(final, output).content.decode()
    renamed = api.container.paper_collections.edit(
        collection.collection_id,
        changes=CollectionEdit(name="Renamed", expected_revision=collection.revision),
    )
    later = compare(api, renamed, content)
    first, second, _ = later.papers
    assert [(item.status, item.last_decision) for item in (first, second)] == [("stale", None)] * 2
    assert [
        (vote.reviewer, vote.decision, vote.collection_revision, vote.stale)
        for vote in first.recorded_decisions
    ] == [("reviewer-a", "include", 1, True), ("reviewer-b", "include", 1, True)]
    previous = later.prisma_updated_review.previous_version
    assert previous is not None and (previous.included, previous.unknown) == (0, 2)
    assert later.totals.included_papers_with_new_notices == 1


def test_http_outputs_are_deterministic_escaped_and_spreadsheet_safe(api: ExplorerAPI) -> None:
    collection = imported(api)
    hostile = "=HYPERLINK(0) | <b>pipe</b> [link](javascript:x)"
    content = ris({"TI": hostile, "PY": "2026"})
    body = {
        "files": {"files": ("update.ris", content)},
        "data": {
            "collection_id": collection.collection_id,
            "collection_revision": str(collection.revision),
        },
    }
    url = "/collections/search-updates/preview"
    replies = {
        output: api.client.post(url, params={"output": output}, **body)
        for output in ("json", "markdown", "csv")
    }
    for output, reply in replies.items():
        assert reply.status_code == 200, reply.text
        assert reply.headers["cache-control"] == "no-store"
        assert reply.content == api.client.post(url, params={"output": output}, **body).content
    assert api.client.post(url, **body).content == replies["json"].content
    assert replies["json"].json()["new_records"][0]["title"] == hostile
    table = list(csv.DictReader(io.StringIO(replies["csv"].text)))
    assert [row["category"] for row in table] == ["'new", *["'not_returned"] * 3]
    assert table[0]["title"] == "'" + hostile
    assert "<b>" not in replies["markdown"].text.replace("\\<b\\>", "")
    assert "\\| \\<b\\>pipe" in replies["markdown"].text

    for response, code in (
        (api.client.post(url, params={"output": "xml"}, **body), "invalid_search_update"),
        (
            api.client.post(url, files=body["files"], data={"new_collection_name": "Other"}),
            "invalid_search_update",
        ),
        (
            api.client.post(url, json={"files": [], "collection_id": "x"}),
            "invalid_reference_import",
        ),
    ):
        assert (response.status_code, response.json()["detail"]["code"]) == (422, code)


def test_http_apply_marks_the_saved_import_as_a_search_update(api: ExplorerAPI) -> None:
    collection = imported(api)
    files = {"files": ("update.nbib", nbib(article("99", MELATONIN, year="2026")))}
    target = {
        "collection_id": collection.collection_id,
        "collection_revision": str(collection.revision),
    }
    bad = api.client.post(
        "/collections/imports/preview", files=files, data={**target, "search_update": "perhaps"}
    )
    assert (bad.status_code, bad.json()["detail"]["code"]) == (422, "invalid_reference_import")
    preview = api.client.post(
        "/collections/imports/preview", files=files, data={**target, "search_update": "true"}
    ).json()
    saved = api.client.post("/collections/imports", json={"draft_id": preview["draft_id"]}).json()
    assert saved["record"]["kind"] == "search_update"


def test_browser_import_page_compares_and_marks_an_update(api: ExplorerAPI) -> None:
    collection = imported(api)
    assert "search_update" not in api.client.get("/explore/collections/import").text
    page = ExplorerDOM(
        api.client.get(
            "/explore/collections/import",
            params={"collection_id": collection.collection_id, "collection_revision": 1},
        ).text
    ).root
    fields = {
        node.attrs["name"]: node.attrs["value"]
        for node in page.by_tag("input")
        if node.attrs.get("type") == "hidden"
    } | {"format": "auto"}
    files = {"files": ("update.nbib", nbib(article("99", MELATONIN, year="2026")))}
    action = page.by_id("compare-search-update").attrs["formaction"]
    report = api.client.post(action, files=files, data=fields)
    assert report.status_code == 200 and report.text.startswith("# Search update report")
    assert report.headers["content-disposition"].endswith('-r1.md"')

    purpose = page.by_id("search-update").attrs["name"]
    preview = api.client.post(
        "/explore/collections/import",
        files=files,
        data={**fields, purpose: "true"},
        headers=ORIGIN,
    )
    draft = re.search(r'name="draft_id" value="(imd_[0-9a-f]{32})"', preview.text)
    assert draft is not None
    service(api).commit(draft.group(1))
    kinds = [record.kind for record in service(api).history(collection.collection_id).imports]
    assert kinds == ["search_update", "import"]


def test_import_records_saved_before_this_feature_read_as_plain_imports(api: ExplorerAPI) -> None:
    collection = imported(api)
    ((stored,),) = rows(api, "SELECT record FROM reference_imports")
    record = json.loads(str(stored))
    del record["kind"]
    with closing(sqlite3.connect(api.path)) as connection, connection:
        connection.execute("UPDATE reference_imports SET record = ?", (json.dumps(record),))
    (read,) = service(api).history(collection.collection_id).imports
    assert read.kind == "import"


def checks(report: SearchUpdateReport) -> list[tuple[tuple[int, int], list[str], list[str]]]:
    """Each notice to check by hand: its record, what it says and the titles it may concern."""
    titles = {item.document_id: item.title for item in report.papers}
    return [
        (
            item.record,
            [notice.field for notice in item.notices],
            [titles[i] for i in item.candidates],
        )
        for item in report.check_by_hand
    ]


def collect(
    api: ExplorerAPI, *papers: tuple[str, dict[str, str]], decisions: tuple[Decision, ...] = ()
) -> PaperCollection:
    """A collection of stored papers with exactly these titles and metadata."""
    names = [f"paper-{number}" for number in range(len(papers))]
    for name, (title, metadata) in zip(names, papers, strict=True):
        seed(api, name, title, **metadata)
    collection = api.container.paper_collections.create(name="Stored", document_ids=names)
    decide(api, collection, *decisions)
    return collection


def test_csl_json_status_marks_a_retraction(api: ExplorerAPI) -> None:
    item = {"title": CAFFEINE, "DOI": "10.5555/caffeine", "status": "Retracted"}
    note = {"title": NAPPING, "PMID": "12", "note": "Retraction in: J Synth. 2026. PMID: 901"}
    content = json.dumps([item, note]).encode()
    report = compare(api, imported(api), content, suffix="json")
    assert notices(paper(report, CAFFEINE)) == [("retraction", "status", False, False)]
    assert notices(paper(report, NAPPING)) == [("retraction", "note", False, False)]


def test_identifiers_added_by_a_matched_record_link_a_separate_notice(api: ExplorerAPI) -> None:
    collection = collect(
        api, ("Stored with a DOI only", {"doi": "10.5555/a"}), decisions=("include",)
    )
    table = b"title,doi,pmid\nStored with a DOI only,10.5555/a,11\n"
    notice = article("601", "Retraction notice", ("ROF", "J Synth. 2021;1:1. PMID: 11"))
    again = article("11", "Another spelling of that paper")
    files = [
        UploadedFile("scopus.csv", table),
        UploadedFile("pubmed.nbib", nbib(notice, again)),
    ]
    report = compare_search_update(api.container.paper_screening, files, into(collection))
    assert notices(report.papers[0]) == [("retraction", "ROF", False, True)]
    assert report.totals.included_papers_with_new_notices == 1
    # The import would add the PMID-only copy, so the report says which paper it may repeat.
    copy = next(item for item in report.new_records if item.pmid == "11")
    assert copy.possible_papers == ("paper-0",)


def test_a_chain_that_leads_to_two_papers_is_checked_by_hand(api: ExplorerAPI) -> None:
    collection = collect(
        api,
        ("An excluded paper with a DOI", {"doi": "10.5555/a"}),
        ("An included paper with a PMID", {"pmid": "22"}),
        decisions=("exclude", "include"),
    )
    table = b"title,doi,pmid\nJoins both,10.5555/a,22\nAdds a DOI,10.5555/z,22\n"
    notice = ris({"TI": "Retraction note", "N1": "Retraction of: J. doi: 10.5555/z"})
    files = [UploadedFile("a.csv", table), UploadedFile("b.ris", notice)]
    report = compare_search_update(api.container.paper_screening, files, into(collection))
    assert [item.notices for item in report.papers] == [(), ()]
    assert checks(report) == [
        ((2, 1), ["N1"], ["An included paper with a PMID", "An excluded paper with a DOI"])
    ]


def test_ris_pmid_comes_from_the_record_and_never_from_a_relation_note(api: ExplorerAPI) -> None:
    collection = collect(api, ("Stored with a PMID only", {"pmid": "11"}), decisions=("include",))
    record = {
        "TI": "Stored with a PMID only",
        "AN": "11",
        "UR": "https://pubmed.ncbi.nlm.nih.gov/11/",
        "N1": "Retraction in: Journal. PMID: 901",
    }
    report = compare(api, collection, ris(record), suffix="ris")
    assert report.new_records == ()
    assert report.papers[0].outcome == "returned"
    assert notices(report.papers[0]) == [("retraction", "N1", False, False)]
    note_only = parse_reference_file(
        ris(
            {"TI": "First", "N1": "Comment in: Journal. PMID: 901"},
            {"TI": "Second", "N1": "PMID: 12 Comment in: Journal. PMID: 901"},
        ),
        file_name="a.ris",
    )
    assert [item.pmid for item in note_only.records] == ["", "12"]


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        (
            "nbib",
            nbib(
                article(
                    "11",
                    CAFFEINE,
                    ("PT", "Retracted Publication"),
                    *(("AU", f"Author {number}") for number in range(101)),
                )
            ),
        ),
        ("nbib", nbib(article("11", CAFFEINE, ("RIN", "J. 2026"), ("AB", "x" * 20_001)))),
        ("nbib", nbib(article("11", CAFFEINE, ("RIN", "J. 2026"))) + b"not a tag line\n"),
        ("nbib", nbib([("PMID", "11"), ("PT", "Retracted Publication")])),
        ("nbib", nbib(article("11", CAFFEINE, ("RIN", "J. 2026"), ("AB", "a\x01b")))),
        ("ris", ris({"TI": CAFFEINE, "DO": "10.5555/caffeine", "M3": "Retracted"})[:-7]),
        (
            "nbib",
            nbib(
                article(
                    "11",
                    CAFFEINE,
                    ("RIN", "J. 2026"),
                    *(("OT", f"{number}" + "\u00e9" * 190) for number in range(50)),
                )
            ),
        ),
    ],
    ids=["authors", "abstract", "malformed", "untitled", "control", "unterminated", "metadata"],
)
def test_a_record_that_cannot_be_imported_still_warns(
    api: ExplorerAPI, suffix: str, content: bytes
) -> None:
    collection = imported(api)
    decide(api, collection, "include")
    report = compare(api, collection, content, suffix=suffix)
    assert report.totals.records_skipped == 1 and report.new_records == ()
    assert [(item.kind, item.record) for item in paper(report, CAFFEINE).notices] == [
        ("retraction", (1, 1))
    ]
    assert paper(report, CAFFEINE).outcome == "possibly_returned"
    assert report.totals.included_papers_with_new_notices == 1


def test_a_retracted_title_prefix_without_identifiers_is_checked_by_hand(
    api: ExplorerAPI,
) -> None:
    collection = collect(api, (CAFFEINE, {"year": "2021"}), decisions=("include",))
    content = ris({"TI": f"RETRACTED: {CAFFEINE}", "PY": "2021"})
    report = compare(api, collection, content, suffix="ris")
    assert checks(report) == [((1, 1), ["title"], [CAFFEINE])]
    assert report.totals.included_papers_to_check_by_hand == 1
    assert report.papers[0].outcome == "possibly_returned"
    (added,) = report.new_records
    assert added.possible_papers == ("paper-0",)
    text = export_search_update(report, "markdown").content.decode()
    assert text.index("Notices to check by hand") < text.index("## Summary")
    table = list(csv.DictReader(io.StringIO(export_search_update(report, "csv").content.decode())))
    assert [row["category"] for row in table] == ["'new", "'check_by_hand", "'possibly_returned"]
    assert table[1]["possible_papers"] == "'paper-0"


def test_one_record_returns_one_paper_and_warns_about_every_copy(api: ExplorerAPI) -> None:
    collection = collect(
        api,
        (CAFFEINE, {"year": "2021"}),
        (CAFFEINE + ".", {"year": "2021"}),
        decisions=("exclude", "include"),
    )
    content = nbib(article("11", CAFFEINE, ("PT", "Retracted Publication")))
    report = compare(api, collection, content)
    assert [item.outcome for item in report.papers] == ["returned", "possibly_returned"]
    assert (report.totals.papers_returned, report.totals.records_already_in_collection) == (1, 1)
    assert checks(report) == [((1, 1), ["publication type"], [CAFFEINE + ".", CAFFEINE])]
    assert report.totals.included_papers_to_check_by_hand == 1


def test_a_published_notice_is_never_taken_for_the_paper(api: ExplorerAPI) -> None:
    collection = collect(api, (CAFFEINE, {"year": "2021"}), decisions=("include",))
    concern = article(
        "43261658",
        f"Expression of Concern: Tu et al. {CAFFEINE}. J. Synth. 2014, 15, 20486-20499.",
        year="2026",
    )
    concern[-1] = ("PT", "Expression of Concern")
    same_title = [*article("700", CAFFEINE)[:-1], ("PT", "Retraction Notice")]
    unlinked = [
        *article("701", "Retraction of an unrelated study")[:-1],
        ("PT", "Retraction Notice"),
    ]
    report = compare(api, collection, nbib(concern, same_title, unlinked))
    assert checks(report) == [
        ((1, 1), ["title", "publication type"], [CAFFEINE]),
        ((1, 2), ["publication type"], [CAFFEINE]),
        ((1, 3), ["publication type"], []),
    ]
    assert report.papers[0].outcome == "not_from_an_import"
    assert len(report.new_records) == 3
    assert all(item.notices == () for item in report.new_records)
    text = export_search_update(report, "markdown").content.decode()
    assert "no paper in the collection found" in text

    # After the notices are added, the paper itself must still match and import normally.
    target = into(collection).model_copy(update={"search_update": True})
    files = [UploadedFile("notices.nbib", nbib(same_title))]
    updated = service(api).commit(service(api).preview(files, target).draft_id).collection
    later = compare(api, updated, ris({"TI": CAFFEINE, "PY": "2021"}), suffix="ris")
    assert [item.outcome for item in later.papers] == ["returned", "not_returned"]


def test_votes_from_different_revisions_never_become_a_team_verdict(api: ExplorerAPI) -> None:
    collection = imported(api)

    def vote(reviewer: str, index: int, revision: int, decision: str = "include") -> None:
        response = api.client.put(
            f"/collections/{collection.collection_id}/reviewer-screening/"
            f"{collection.document_ids[index]}",
            json={
                "reviewer": reviewer,
                "collection_revision": revision,
                "expected_decision_revision": 0,
                "decision": decision,
                "reason": "Synthetic reason",
            },
        )
        assert response.status_code == 200, response.text

    def rename(revision: int) -> PaperCollection:
        return api.container.paper_collections.edit(
            collection.collection_id,
            changes=CollectionEdit(name=f"Name {revision}", expected_revision=revision),
        )

    vote("reviewer-a", 0, 1)
    rename(1)
    vote("reviewer-b", 0, 2)
    latest = rename(2)
    api.client.put(
        f"/collections/{collection.collection_id}/screening-protocol",
        json={
            "blind": False,
            "exclusion_reasons_must_match": False,
            "expected_protocol_revision": 0,
            "changed_by": "lead",
        },
    ).raise_for_status()
    report = compare(api, latest, FIRST_SEARCH)
    first = report.papers[0]
    assert (first.status, first.last_decision) == ("stale", None)
    assert [
        (item.reviewer, item.collection_revision, item.stale) for item in first.recorded_decisions
    ] == [("reviewer-a", 1, True), ("reviewer-b", 2, True)]
    previous = report.prisma_updated_review.previous_version
    assert previous is not None and (previous.included, previous.unknown) == (0, 1)
    assert "reviewer-a: include" in export_search_update(report, "csv").content.decode()


def test_a_citation_in_brackets_still_names_its_doi(api: ExplorerAPI) -> None:
    collection = collect(
        api,
        ("Stored with a plain DOI", {"doi": "10.5555/caffeine"}),
        ("Stored with brackets in its DOI", {"doi": "10.1016/s0140-6736(97)11096-0"}),
    )
    record = [("PMID", "600"), ("TI", "Retraction notice")]
    record += [
        ("ROF", "J Synth. 2021;1:1 (doi: 10.5555/caffeine)."),
        ("ROF", "Lancet. 1998 (doi: 10.1016/S0140-6736(97)11096-0)."),
    ]
    report = compare(api, collection, nbib(record))
    assert [len(item.notices) for item in report.papers] == [1, 1]


def test_web_of_science_type_for_a_concern_marks_the_paper(api: ExplorerAPI) -> None:
    table = (
        f"PT\tTI\tDI\tDT\nJ\t{CAFFEINE}\t10.5555/caffeine\t"
        "Article; Publication with Expression of Concern\n"
    )
    report = compare(api, imported(api), table.encode(), suffix="tsv")
    assert notices(paper(report, CAFFEINE)) == [("expression_of_concern", "DT", False, False)]


def test_a_copy_that_keeps_the_stored_types_means_no_change(api: ExplorerAPI) -> None:
    retyped = article("11", CAFFEINE, ("PT", "Randomized Controlled Trial"))
    both = compare(api, imported(api), nbib(retyped), nbib(article("11", CAFFEINE)))
    assert paper(both, CAFFEINE).changes == ()


def test_a_notice_reaches_a_new_record_through_its_duplicate(api: ExplorerAPI) -> None:
    table = f"title,doi,pmid\n{MELATONIN},10.5555/m,\nCopy,10.5555/m,99\n".encode()
    notice = nbib(article("601", "Retraction notice", ("ROF", "J. 2026. PMID: 99")))
    files = [UploadedFile("a.csv", table), UploadedFile("b.nbib", notice)]
    report = compare_search_update(api.container.paper_screening, files, into(imported(api)))
    assert [item.field for item in report.new_records[0].notices] == ["ROF"]


def test_many_notices_are_bounded_and_never_hide_the_other_kind(
    api: ExplorerAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = [("RIN", f"Journal {number}") for number in range(30)] + [("ECI", "Journal")]
    content = nbib(article("11", CAFFEINE, *notes))
    collection = imported(api)
    found = paper(compare(api, collection, content), CAFFEINE)
    assert [item.kind for item in found.notices].count("retraction") == 20
    assert [item.kind for item in found.notices].count("expression_of_concern") == 1
    assert found.notices_omitted == 10
    monkeypatch.setattr("storage.search_update.MAX_NOTICES", 30)
    with pytest.raises(CollectionError) as refused:
        compare(api, collection, content)
    assert (refused.value.code, refused.value.status_code) == (
        "search_update_too_many_notices",
        413,
    )


RANDOM_CASES = 40


def test_no_retraction_of_a_stored_paper_is_lost_in_random_exports(api: ExplorerAPI) -> None:
    """Whatever identifiers survive, a retraction reaches its paper or the by-hand list."""
    rng = random.Random(20261231)  # noqa: S311
    warned = 0
    for case in range(RANDOM_CASES):
        works = [
            {"doi": f"10.5555/w{n}", "pmid": str(100 + n), "title": f"Synthetic sleep trial {n}"}
            for n in range(8)
        ]
        stored = [(work, {k for k in ("doi", "pmid") if rng.random() < 0.5}) for work in works[:6]]
        for number, (work, known) in enumerate(stored):
            metadata = {name: work[name] for name in known} | {"year": "2020"}
            seed(api, f"case-{case}-{number}", work["title"], **metadata)
        collection = api.container.paper_collections.create(
            name=f"Case {case}", document_ids=[f"case-{case}-{n}" for n in range(6)]
        )
        records: list[dict[str, str]] = []
        facts: list[tuple[dict[str, str], set[str], bool]] = []
        for _ in range(10):
            work = rng.choice(works)
            given = {name for name in ("doi", "pmid", "title") if rng.random() < 0.6}
            retracted = rng.random() < 0.5
            record = {"TI": work["title"] if "title" in given else f"Other {rng.random()}"}
            record |= {"PY": rng.choice(["2020", "2021"])}
            record |= {"DO": work["doi"]} if "doi" in given else {}
            record |= {"AN": f"PMID: {work['pmid']}"} if "pmid" in given else {}
            if retracted:
                sign = rng.choice(["title", "M3", "in", "of"])
                if sign == "title":
                    record["TI"] = f"RETRACTED: {record['TI']}"
                elif sign == "M3":
                    record["M3"] = "Retracted Publication"
                elif sign == "in":
                    record["N1"] = "Retraction in: J. PMID: 999999"
                else:
                    record = {"TI": "Notice", "N1": f"Retraction of: J. PMID: {work['pmid']}"}
                    given = {"pmid"}
            if rng.random() < 0.2:
                record["VL"] = "9" * 65  # Over a limit, so the import skips the record.
            records.append(record)
            facts.append((work, given, retracted))
        report = compare(api, collection, ris(*records), suffix="ris")
        by_hand = {name for item in report.check_by_hand for name in item.candidates}
        for item, (work, known) in zip(report.papers, stored, strict=True):
            own = [(given, retracted) for other, given, retracted in facts if other is work]
            reachable = known | {"title"}
            for _ in own:
                for given, _ in own:
                    reachable |= given if given & reachable else set()
            if any(retracted and given & reachable for given, retracted in own):
                assert item.notices or item.document_id in by_hand, (case, item.title)
                warned += 1
            elif not any(retracted for _, retracted in own):
                assert item.notices == (), (case, item.title)
    assert warned > RANDOM_CASES


def test_an_explicit_pmid_wins_over_an_accession_number_of_another_database(
    api: ExplorerAPI,
) -> None:
    collection = collect(api, ("Another paper", {"pmid": "12345678"}))
    record = {
        "TI": "A study from Embase",
        "DB": "Embase and MEDLINE",
        "AN": "12345678",
        "N1": "PMID: 23456789",
        "UR": "https://pubmed.ncbi.nlm.nih.gov/23456789/",
    }
    report = compare(api, collection, ris(record), suffix="ris")
    assert [item.pmid for item in report.new_records] == ["23456789"]


@pytest.mark.parametrize("gap", ["  ", "\t", "\u00a0"])
def test_spacing_never_turns_the_notice_into_the_paper(api: ExplorerAPI, gap: str) -> None:
    note = f"Retraction{gap}in: Journal. PMID: 901"
    parsed = parse_reference_file(
        ris({"TI": "Ordinary study", "N1": note, "AN": "PMID: 11"}, {"TI": "Other", "N1": note}),
        file_name="a.ris",
    )
    assert [item.pmid for item in parsed.records] == ["11", ""]
    assert [[n.kind for n in item.notices] for item in parsed.records] == [["retraction"]] * 2


@pytest.mark.parametrize("notice_first", [True, False])
@pytest.mark.parametrize("mark", ["Retraction Notice", "Expression of Concern"])
def test_a_notice_with_the_same_content_never_replaces_its_article(
    api: ExplorerAPI, notice_first: bool, mark: str
) -> None:
    article_only = {"TI": CAFFEINE, "PY": "2021"}
    records = [{**article_only, "M3": mark}, article_only]
    content = ris(*(records if notice_first else reversed(records)))
    preview = service(api).preview([UploadedFile("a.ris", content)], new("Both"))
    assert [item.status for item in preview.candidates] == ["new", "new"]
    result = service(api).commit(preview.draft_id)
    assert len(result.collection.document_ids) == 2
    again = service(api).preview([UploadedFile("a.ris", content)], into(result.collection))
    assert [item.status for item in again.candidates] == ["duplicate_in_collection"] * 2


def test_an_article_about_retraction_still_matches_on_title_and_year(api: ExplorerAPI) -> None:
    record = {"TI": "Retraction: how journals withdraw papers", "PY": "2021"}
    collection = imported(api, ris(record), name="a.ris")
    preview = service(api).preview(
        [UploadedFile("b.ris", ris({**record, "AB": "Now with an abstract."}))], into(collection)
    )
    assert [item.match_reason for item in preview.candidates] == ["title_year"]


def test_csl_references_are_read_like_a_note(api: ExplorerAPI) -> None:
    item = {
        "title": CAFFEINE,
        "DOI": "10.5555/caffeine",
        "references": "Retraction in: J Synth. 2026. PMID: 901",
    }
    report = compare(api, imported(api), json.dumps([item]).encode(), suffix="json")
    assert notices(paper(report, CAFFEINE)) == [("retraction", "references", False, False)]


@pytest.mark.parametrize(
    ("header", "value"),
    [
        ("Document Type", "Retracted"),
        ("DT", "Retracted Publication"),
        ("Notes", "Retraction in: J"),
    ],
)
def test_every_type_and_note_column_is_searched(api: ExplorerAPI, header: str, value: str) -> None:
    table = f"Title,DOI,Type,{header}\n{CAFFEINE},10.5555/caffeine,,{value}\n".encode()
    report = compare(api, imported(api), table, suffix="csv")
    assert [item.kind for item in paper(report, CAFFEINE).notices] == ["retraction"]


def test_a_notice_seen_only_by_another_collection_still_warns(api: ExplorerAPI) -> None:
    retracted = nbib(article("11", CAFFEINE, ("RIN", "J. 2026")))
    imported(api, retracted)
    preview = service(api).preview(
        [UploadedFile("old.nbib", nbib(article("11", CAFFEINE)))], new("Second review")
    )
    second = service(api).commit(preview.draft_id)
    assert second.record.papers[0].created is False
    decide(api, second.collection, "include")
    report = compare(api, second.collection, retracted)
    assert notices(report.papers[0]) == [("retraction", "RIN", False, False)]
    assert report.totals.included_papers_with_new_notices == 1


def test_a_notice_about_several_papers_reaches_all_of_them(api: ExplorerAPI) -> None:
    collection = collect(
        api,
        ("First affected paper", {"pmid": "11"}),
        ("Second affected paper", {"pmid": "12"}),
        ("Third affected paper", {"doi": "10.5555/c"}),
        ("Fourth affected paper", {"doi": "10.5555/d"}),
        ("Fifth affected paper", {"pmid": "15"}),
        ("Unaffected paper", {"pmid": "16"}),
    )
    note = (
        "Retraction of: J A. PMID: 11. J B. PMID: 12, 15. "
        "J C. doi: 10.5555/c;10.5555/d. Comment in: J D. PMID: 16"
    )
    report = compare(api, collection, ris({"TI": "Notice", "N1": note}), suffix="ris")
    assert [len(item.notices) for item in report.papers] == [1, 1, 1, 1, 1, 0]


def test_markdown_never_hides_a_kind_of_notice_or_a_candidate(api: ExplorerAPI) -> None:
    same = [(CAFFEINE, {"year": str(1950 + number)}) for number in range(40)]
    collection = collect(api, *same)
    long_note = "Retraction in: " + "x" * 600
    record = {
        "TI": f"RETRACTED: {CAFFEINE}",
        "N1": f"{long_note} Retracted in: {'y' * 600} Expression of concern in: J. 2026",
    }
    text = export_search_update(
        compare(api, collection, ris(record), suffix="ris"), "markdown"
    ).content.decode()
    by_hand = text.split("## Notices to check by hand")[1].split("\n## ")[0]
    rows_by_hand = [line for line in by_hand.splitlines() if line.startswith("| 1\\:1")]
    assert len(rows_by_hand) == 4
    assert "expression of concern" in by_hand
    assert all(row.count("Caffeine timing") >= 40 for row in rows_by_hand)
    new_records = text.split("## Retractions and concerns on new records")[1].split("\n## ")[0]
    assert "expression of concern" in new_records


def test_markdown_lists_notices_that_an_import_already_recorded(api: ExplorerAPI) -> None:
    content = nbib(article("11", CAFFEINE, ("RIN", "J. 2026")))
    text = export_search_update(compare(api, imported(api, content), content), "markdown")
    recorded = text.content.decode().split("## Notices already recorded at import")[1]
    assert "Caffeine timing" in recorded.split("\n## ")[0]


@pytest.mark.parametrize("title", [f"Retraction of: {CAFFEINE}", f"Retraction to: {CAFFEINE}"])
def test_a_notice_known_only_by_its_title_is_checked_by_hand(api: ExplorerAPI, title: str) -> None:
    report = compare(api, imported(api), ris({"TI": title, "PY": "2026"}), suffix="ris")
    assert checks(report) == [((1, 1), ["title"], [CAFFEINE])]


def test_a_huge_bracketed_citation_is_read_quickly(api: ExplorerAPI) -> None:
    note = "Retraction of: J. doi: 10.5555/" + "x)" * 400_000 + " PMID: 11"
    report = compare(api, imported(api), ris({"TI": "Notice", "N1": note}), suffix="ris")
    assert [item.field for item in paper(report, CAFFEINE).notices] == ["N1"]


def test_a_notice_imported_before_notices_had_their_own_id_still_matches(api: ExplorerAPI) -> None:
    table = f"title,year,type\n{CAFFEINE},2021,Retraction Notice\n".encode()
    files = [UploadedFile("old.csv", table)]
    (record,) = parse_reference_file(table, file_name="old.csv").records
    metadata = {"year": "2021", "publication_type": "Retraction Notice"}
    seed(api, _old_notice_id(record)[1], CAFFEINE, **metadata)
    collection = api.container.paper_collections.create(
        name="Old", document_ids=[_old_notice_id(record)[1]]
    )
    preview = service(api).preview(files, into(collection))
    assert statuses(preview) == [(1, 1, "duplicate_in_collection", "document_id")]


def test_a_paper_with_its_own_concern_note_still_matches_on_title_and_year(
    api: ExplorerAPI,
) -> None:
    def table(abstract: str) -> bytes:
        note = "Expression of concern in: J. 2026"
        header = "title,year,abstract,type,notes"
        return f"{header}\n{CAFFEINE},2021,{abstract},Expression of Concern,{note}\n".encode()

    collection = imported(api, table("Old"), name="a.csv")
    preview = service(api).preview([UploadedFile("b.csv", table("New"))], into(collection))
    assert statuses(preview) == [(1, 1, "duplicate_in_collection", "title_year")]


def test_an_unclear_concern_follows_identifiers_of_other_records(api: ExplorerAPI) -> None:
    collection = collect(api, ("Stored with a DOI only", {"doi": "10.5555/a"}))
    concern = [*article("11", "Differently worded")[:-1], ("PT", "Expression of Concern")]
    files = [
        UploadedFile("a.csv", b"title,doi,pmid\nAny,10.5555/a,11\n"),
        UploadedFile("b.nbib", nbib(concern)),
    ]
    report = compare_search_update(api.container.paper_screening, files, into(collection))
    assert checks(report) == [((2, 1), ["publication type"], ["Stored with a DOI only"])]


def test_unreadable_metadata_and_too_many_candidates_are_refused(
    api: ExplorerAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = collect(api, ("Large metadata", {"doi": "10.5555/a", "note": "x" * 70_000}))
    with pytest.raises(CollectionError) as refused:
        compare(api, large, FIRST_SEARCH)
    assert refused.value.code == "search_update_metadata_too_large"
    monkeypatch.setattr("storage.search_update.MAX_MENTIONS", 0)
    content = ris({"TI": f"RETRACTED: {CAFFEINE}", "PY": "2021"})
    with pytest.raises(CollectionError) as many:
        compare(api, imported(api), content, suffix="ris")
    assert many.value.code == "search_update_too_many_candidates"


def test_csv_separates_new_from_recorded_notices_and_counts_omissions(api: ExplorerAPI) -> None:
    titles = {"year": "2021", "publication_type": "Retracted Publication"}
    collection = collect(api, (CAFFEINE, titles))
    notes = " ".join(f"Expression of concern in: J {number}." for number in range(25))
    record = {"TI": f"RETRACTED: {CAFFEINE}", "PY": "2026", "N1": notes}
    report = compare(api, collection, ris(record), suffix="ris")
    table = list(csv.DictReader(io.StringIO(export_search_update(report, "csv").content.decode())))
    added, by_hand = table[0], table[1]
    assert added["notices_omitted"] == "'5"
    assert "expression of concern" in by_hand["new_notices"]
    assert "retraction (" not in by_hand["new_notices"]
    assert "retraction (" in by_hand["recorded_notices"]
    assert "5 more notices" in export_search_update(report, "markdown").content.decode()

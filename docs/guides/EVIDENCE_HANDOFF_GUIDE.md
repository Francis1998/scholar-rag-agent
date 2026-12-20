# Check a colleague's citations from the JSON export alone

You received a saved answer, but not the sender's database. Does citation 1
really lead to the passage its snippet quotes? A matching context digest cannot
answer that question: the citation links live **outside** the hashed text.

Use the [synthetic astronomy export](../assets/exoplanet-evidence.json) from the
[two-method comparison](EXOPLANET_REVIEW_GUIDE.md). The sender recorded run
`69180c16-660f-42ca-85cd-f7476c516b2d`. Its answer used `fake` with no model ID.
You need only **Bash and Python 3.11+**, not the application, `uv`, a server,
SQLite, keys, a model download or network access. Start at the repository root
and use the same Bash session throughout. Both steps leave the file untouched.

## 1. Check the frozen passages, then follow the final citations

The function below checks the run ID on a small, trusted version-1.0 export. It rebuilds
the exact context in **final source order**, then looks up each final citation
by **chunk ID**, not by its position in the answer. It prints the mapping only
after all citations pass. `-I -S` keeps project and site packages out of the
review; the checks do not depend on Python assertions.

```bash
check_citations() {
  python3 -I -S - "$1" "$2" <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


bundle = json.loads(Path(sys.argv[1]).read_bytes())
if not sys.argv[2] or bundle["run_id"] != sys.argv[2]:
    sys.exit("STOP: unexpected run ID")
snapshot = bundle["snapshot"]
if (
    bundle["schema_version"] != "1.0"
    or bundle["status"] != "DONE"
    or snapshot["schema_version"] != "1.0"
    or snapshot["context_format"] != "chunk-id-title-text-v1"
):
    sys.exit("STOP: expected a completed v1 export")

by_id = {}
lines = []
for rank, source in enumerate(snapshot["sources"], 1):
    chunk = source["chunk"]
    key = chunk["chunk_id"]
    if type(source["rank"]) is not int or source["rank"] != rank or key in by_id:
        sys.exit("STOP: ambiguous source order or ID")
    if digest(chunk["text"]) != source["text_sha256"]:
        sys.exit(f"STOP: passage {rank} changed")
    by_id[key] = (rank, chunk)
    lines.append(f"[{key}] {chunk['title']}: {chunk['text']}")

context = "\n".join(lines)
request = snapshot["request"]
if (
    list(by_id) != request["citation_chunk_ids"]
    or context != request["context"]
    or digest(context) != snapshot["context_sha256"]
):
    sys.exit("STOP: frozen context mismatch")

citations = bundle["answer"]["citations"]
links = bundle["citation_evidence"]
if not citations or len(citations) != len(links):
    sys.exit("STOP: no final citations or incomplete mapping")
rows = []
for number, (citation, link) in enumerate(zip(citations, links, strict=True), 1):
    key = citation["chunk_id"]
    if key not in by_id:
        sys.exit(f"STOP: citation {number} has no frozen source")
    rank, chunk = by_id[key]
    if (
        type(link["citation_number"]) is not int
        or type(link["evidence_rank"]) is not int
        or link["citation_number"] != number
        or link["chunk_id"] != key
        or link["evidence_rank"] != rank
    ):
        sys.exit(f"STOP: citation {number} points to the wrong source")
    if (
        citation["document_id"] != chunk["document_id"]
        or citation["title"] != chunk["title"]
        or citation["snippet"] != chunk["text"][:240]
    ):
        sys.exit(f"STOP: citation {number} does not match the passage")
    rows.append(f"citation {number} -> frozen source {rank}")

print("context:", digest(context))
print(*rows, sep="\n")
PY
}
expected_run=69180c16-660f-42ca-85cd-f7476c516b2d
check_citations docs/assets/exoplanet-evidence.json "$expected_run"
```

Expected output (exit 0):

```text
context: 56ba6e5d2323020cfb25507c41a37e967a8b08ed0ff29617350e34e9ee061f04
citation 1 -> frozen source 1
citation 2 -> frozen source 2
```

Open the JSON as text. The `RETRIEVING` to `REASONING` event lists the transit
chunk **first**, but `snapshot.sources[0]` is **Radial velocity** after reranking.
Its spectral-line shifts belong to citation 1. The brightness dip in **Transit
photometry** belongs to citation 2. The [grounder](../../src/retrieval/citations.py)
copies at most 240 characters into a snippet; read the full `chunk.text` before
judging support. The fake answer echoes the question. **Both links resolve,
but the answer does not explain the difference.** Record those two findings
separately in a review.

## 2. Demonstrate why the digest is not enough

Use Bash process substitution to pass a copy with only the first link redirected to rank 2.
No passage, request, digest or original file changes.

```bash
check_citations <(python3 -I -S - <<'PY'
import json
from pathlib import Path

copy = json.loads(Path("docs/assets/exoplanet-evidence.json").read_bytes())
copy["citation_evidence"][0]["evidence_rank"] = 2
print(json.dumps(copy))
PY
) "$expected_run"
```

Expect **exit 1** with `STOP: citation 1 points to the wrong source` on stderr
and no success output. The passage and context checks passed before the
link check failed. A different failure, such as a missing file, is not a
successful negative control.

## Review a real handoff

Ask for the [original JSON export](EVIDENCE_EXPORT_GUIDE.md) and, separately,
the expected run ID and context digest. Set `expected_run` from that separate
record, not from the received file. Run `check_citations /path/to/bundle.json "$expected_run"`
and compare the printed digest with the record. Only use a permitted, small
export from the standard grounder. Do not run step 2 on private material.
Keep queries, full passages, metadata and answers private.

| Symptom | Next action |
| --- | --- |
| `check_citations: command not found` or syntax error near `(` | Use Bash, not `sh`, and paste step 1 in the same shell. |
| Unexpected run ID or a different digest from the sender's record | Check which export you received. Two runs can share identical passages and still have different answers. |
| JSON or field error, wrong version, changed passage or context | Stop. Request a fresh download of the **same run** rather than reformatting the text, recalculating hashes or rerunning the question. |
| Missing citation, null rank, wrong mapping or snippet mismatch | Check `answer.citations` against `snapshot.sources` and review the export warnings. An empty or unresolved citation list can be a genuine result, not necessarily file damage. Do not fill gaps from today's corpus. |
| Correct links but a weak answer | Compare each claim with the full passage. `claim_evidence` can include proposed references that grounding dropped. Report unsupported statements separately from broken links. |

This is a consistency check for final citations, not schema validation, a
signature, a check of every event or proof of truth. A sender can change the
content and recompute hashes. To see whether the stored papers have changed,
use [corpus drift](CORPUS_DRIFT_GUIDE.md) on the original installation.
`generation.provider` and `generation.model_name` record the provider and
requested ID when known, not a resolved backend version or the receiver's
[current provider defaults](PROVIDER_MODELS_GUIDE.md#selected-defaults).

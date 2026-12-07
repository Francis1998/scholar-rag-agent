# Review two exoplanet detection methods

**Question:** How does transit photometry differ from radial velocity?
One teaching note describes a dip in a star's brightness; the other describes a
shift in the wavelength of its spectral lines. Your job is to check whether the
answer step actually received both passages. These are two original fixtures,
not published papers, observations of a planet, or a benchmark of retrieval quality.

No install needed to review the [measured transcript](../assets/exoplanet-review.txt)
and [full JSON export](../assets/exoplanet-evidence.json). The export is an
unmodified response from the installed `scholar-rag-api` on loopback.

## Run it

From the repository root with Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv run --frozen python -m scripts.demo_exoplanet_review
```

After installing the locked base dependencies, the [script](../../scripts/demo_exoplanet_review.py)
uses HTTPX's in-process ASGI transport to send real requests to the FastAPI
app. No server, `.env`, paid inference, downloaded model, external index, or
cached API response is needed. It creates `exoplanet-demo/` and refuses to
reuse an existing directory; choose a new `--output-dir` for a second run.

## Give a portfolio reviewer three things to check

| Check | Where to look | What this fixture shows |
| --- | --- | --- |
| **Decision** | `preview.json` → `plan.tasks`, `sources`, `evidence_assessment` | `POST /ingest/text` returned two document IDs. `POST /retrieve` scoped to them chose `comparison-evidence` and `contrast-findings`, and prepared two passages without generating or saving a run. |
| **Refusal** | `one-note-events.json` → last transition's `payload.payload` | The database still has both notes, but `/query` was allowed to use only the transit note. With `min_evidence_documents: 2`, it recorded `insufficient_evidence_documents` (observed: 1), an `ERROR` state and no generation record. HTTP 200 alone is not success. |
| **Evidence** | `reader.html` → **Citations**, **Frozen passages**, **Recorded trace**; `evidence.json` → `snapshot`, `generation`, `events` | The same query scoped to both IDs reached `DONE`. The frozen passages match the preview. The `fake` provider echoed the question with chunk IDs; a citation match is not a factual answer. |

Verify the evidence instead of comparing screenshots or UUIDs:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path

out = Path("exoplanet-demo")
preview = json.loads((out / "preview.json").read_bytes())
snapshot = json.loads((out / "evidence.json").read_bytes())["snapshot"]
sample = json.loads(Path("docs/assets/exoplanet-evidence.json").read_bytes())["snapshot"]
assert preview["sources"] == snapshot["sources"]
assert preview["context"] == snapshot["request"]["context"]
digest = hashlib.sha256(preview["context"].encode("utf-8")).hexdigest()
assert digest == snapshot["context_sha256"] == sample["context_sha256"]
print(digest)
PY
```

The digest identifies this exact source order and text, not truth or a signed
record. Run IDs and timestamps change. Sharing an export shares the full
passages, original question and answer; use only material you may disclose.

## Reproduce the animation

The [four-frame GIF](../assets/exoplanet-review.gif) renders fields from the
real command's three JSON outputs: the question and plan, the first sentence
of each retrieved passage, the one-note refusal, and the two-note trace with
its recorded provider and context digest prefix. It is a visualization of
executed output, not a browser recording or a live LLM response. The
[plain-text transcript](../assets/exoplanet-review.txt) includes the full passages and digest.

```bash
uv run --frozen --extra dev python -m scripts.create_exoplanet_review_gif
```

The [renderer](../../scripts/create_exoplanet_review_gif.py) runs the demo in a
fresh scratch directory, removes that directory, then writes the GIF to
`docs/assets/exoplanet-review.gif`. Use `--output another.gif` to keep the original.
Pillow is needed to regenerate the animation, not to run the demo or view the reader.

## Reopen the same run in the public service

```bash
test -f exoplanet-demo/corpus.sqlite3 && \
  SCHOLAR_RAG_DATABASE_PATH="$PWD/exoplanet-demo/corpus.sqlite3" \
  SCHOLAR_RAG_DEFAULT_MODEL=fake \
  OPENAI_API_KEY= ANTHROPIC_API_KEY= GEMINI_API_KEY= MOONSHOT_API_KEY= \
  uv run --frozen scholar-rag-api
```

Open <http://127.0.0.1:8000/explore/runs> to find the `DONE` and `ERROR` runs.
In another terminal at the repository root, read the saved JSON without
rerunning a query (a successful `cmp` prints nothing):

```bash
run_id=$(python3 -c 'import json; print(json.load(open("exoplanet-demo/evidence.json"))["run_id"])')
curl -fsS "http://127.0.0.1:8000/runs/$run_id/export" | cmp exoplanet-demo/evidence.json -
```

Stop the server with Ctrl-C. It has no built-in authentication; keep it on
loopback. Files in `exoplanet-demo/` remain available after shutdown.

## What the agent did (and did not do)

- **Decide:** the [analyzer](../../src/agent/observer.py) recognizes whole-word
  markers such as `differ`; the [planner](../../src/agent/planner.py) creates
  bounded retrieval tasks. It is not an LLM choosing arbitrary tools.
- **Act and record:** the [app wiring](../../src/api/dependencies.py) uses
  deterministic hash vectors, BM25, graph lookup and lexical reranking.
  The [state machine](../../src/agent/state_machine.py) validates transitions;
  the [SQLite event log](../../src/storage/event_log.py) records them. The
  [architecture](../../ARCHITECTURE.md) distinguishes integrated stages from
  opt-in Python helpers. There is no live literature search in this run.
- **Generate:** the [router](../../src/llm/router.py) sends `/query` generation
  down the reasoning route (Anthropic/Claude when configured). Other supported
  [text adapters](../../src/llm/providers.py) are OpenAI/GPT, Google/Gemini
  (speed), and Moonshot/Kimi (cost). Missing preferred adapters fall back to the
  configured default, then OpenAI, then fake. These are single-turn adapters,
  not streaming/tool loops. No live provider or model availability was tested.
- **Bound the claim:** the two-document gate counts documents, not independent
  or high-quality studies. See [Configuration](../../CONFIGURATION.md) for
  keys and model IDs, [Safety](../../SAFETY.md) for limits, and the
  [research workflow guide](RESEARCH_WORKFLOW_GUIDE.md) to adapt the exercise
  to sources you have permission to process.

To run the [walkthrough test](../../tests/test_exoplanet_review_demo.py) and
the [decision regression](../../tests/test_decision_engine.py):

```bash
uv run --frozen --extra dev pytest tests/test_exoplanet_review_demo.py tests/test_decision_engine.py
```

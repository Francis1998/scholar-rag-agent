# Scholar RAG Agent

[![CI](https://github.com/Francis1998/scholar-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Francis1998/scholar-rag-agent/actions/workflows/ci.yml)

**How does transit photometry differ from radial velocity?** Give the agent two
teaching notes. It retrieves one passage about a dip in stellar brightness and
one about shifts in spectral lines. Require two documents but withhold one
note: the run stops before generating an answer.

![Four frames of executed CLI output: the comparison plan, both astronomy passages, an ERROR with one of two documents, and a DONE run with the fake adapter.](docs/assets/exoplanet-review.gif)

[Read the transcript](docs/assets/exoplanet-review.txt) ·
[Inspect the recorded evidence JSON](docs/assets/exoplanet-evidence.json) ·
[Reproduce the animation](docs/guides/EXOPLANET_REVIEW_GUIDE.md#reproduce-the-animation)

## Start offline

With Python 3.11+ and [uv](https://docs.astral.sh/uv/), copy this command.
Already cloned? Run just the last line from the repository root.

```bash
git clone https://github.com/Francis1998/scholar-rag-agent.git && \
  cd scholar-rag-agent && \
  uv run --frozen python -m scripts.demo_exoplanet_review
```

The first install may need internet. The demo itself needs no keys, server,
paper downloads or model weights. Two lines from its output:

```text
One-note control: ERROR (insufficient_evidence_documents; 1/2 documents; 0 generation records)
Two-note run: IDLE -> PLANNING -> RETRIEVING -> REASONING -> ANSWERING -> DONE
```

Open **`exoplanet-demo/reader.html`** in a browser and follow a citation to its
exact passage. `preview.json` holds the context before generation;
`evidence.json` holds the frozen context afterward. Their digests match.
The demo keeps its SQLite database and refuses to overwrite the directory;
pass `--output-dir exoplanet-demo-2` for another run.

## Choose a workflow

- **Bring your own text.** [Start the loopback API](QUICKSTART.md#3-start-an-isolated-offline-api)
  and [ingest a passage you may process](QUICKSTART.md#4-ingest-text-and-ask-a-question).
- **Review a saved answer.** Open its frozen sources, choose a verdict, preview
  your comment, then save. The [browser walkthrough](docs/guides/SAVED_ANSWER_REVIEW_WORKBENCH_GUIDE.md#native-browser-workflow)
  shows what persists; a human verdict does not change the original answer.

[![Saved-answer review form: open the four-frame sequence of actual local browser renderings.](docs/assets/saved-answer-review-workbench.png)](docs/assets/saved-answer-review-workbench.gif)

Select the still to play the browser sequence, or
[read its text alternative](docs/assets/saved-answer-review-workbench.txt).
Working on a review? The [guide index](docs/README.md#start-here) covers importing
search results, screening papers, extracting quoted values into an evidence
table, and drawing a PRISMA flow diagram from the recorded decisions.

## What actually runs

The astronomy example sends requests to the real FastAPI app in-process. A
keyword planner selects tasks; hash-vector and BM25 retrieval, graph lookup
and lexical reranking prepare the passages. SQLite records state transitions
and the context used for the answer. See the [retrieval pipeline](ARCHITECTURE.md#retrieval-pipeline).

**The notes are fixtures; the answer is a placeholder.** The `fake` adapter echoes
the question with chunk IDs; it does not explain astronomy. The two-document
gate counts distinct document IDs, not independent studies or scientific
support. Exports contain source text. Keep the unauthenticated service on
loopback and read the [safety limits](SAFETY.md) before using your own material.

Live text generation is optional. See [configuration](CONFIGURATION.md) and
[provider defaults and routing](docs/guides/PROVIDER_MODELS_GUIDE.md#selected-defaults);
the demo does not call or benchmark those providers.

## Contributing

See [Contributing](CONTRIBUTING.md) for the test matrix, lint, typing and
coverage checks, and [Security](SECURITY.md) for private vulnerability reports.

## License

[Apache-2.0](LICENSE). Papers and third-party content retain their own terms.

# SourceAuthorityGate Guide

![SourceAuthorityGate demo](../assets/source-authority-gate.gif)

Local retrieval postprocessor for GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon / Kimi K3.1 Pro pipelines (not a DOI connector).

Inspired by LlamaIndex/Haystack metadata boost and filter postprocessors. Boosts (and optionally filters) hits using ``source_authority`` / venue-tier ``high`` / ``medium`` / ``low`` metadata, with an optional venue map and ``min_authority`` floor.

## Usage

```python
from retrieval.source_authority_gate import SourceAuthorityGate
```

See unit tests for edge cases.

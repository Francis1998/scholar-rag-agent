# DepletionOfSusceptiblesCueExtractor Guide

![DepletionOfSusceptiblesCueExtractor](../assets/depletion-of-susceptibles-cues.gif)

Offline cue extractor. Never network I/O. Gap vs Elicit/Consensus/AJE depletion-of-susceptibles cue extractors.

Optional narrative via **GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon / Kimi K3.1 Pro**.

Distinct from `HealthyWorkerEffectCueExtractor` / `SelectionBiasCueExtractor`.

## Usage

```python
from retrieval.depletion_of_susceptibles_cues import DepletionOfSusceptiblesCueExtractor

rows = [{"paper_id": "p1", "abstract": "We discuss depletion of susceptibles."}]
print(DepletionOfSusceptiblesCueExtractor().extract(rows)[0].flagged)
```

## Safety

Advisory cues only. Humans decide.

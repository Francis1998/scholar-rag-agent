# HealthyWorkerEffectCueExtractor Guide

![HealthyWorkerEffectCueExtractor flow](../assets/healthy-worker-effect-cue-extractor.gif)

Offline cue extractor. Never network I/O.

Gap vs Elicit/Consensus/AJE healthy-worker-effect cue extractors.

Optional polish via **GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon / Kimi K3.1 Pro**.

## Usage

```python
from retrieval.healthy_worker_effect_cues import HealthyWorkerEffectCueExtractor

cues = HealthyWorkerEffectCueExtractor().extract([{"paper_id": "p1", "abstract": "..."}])
print(cues[0].flagged)
```

## Safety

Advisory cues only. Humans decide evidence grading.

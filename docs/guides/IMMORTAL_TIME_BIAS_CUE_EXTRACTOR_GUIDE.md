# ImmortalTimeBiasCueExtractor Guide

![ImmortalTimeBiasCueExtractor flow](../assets/immortal-time-bias-cue-extractor.gif)

Offline cue extractor. Never network I/O. Gap vs Elicit/Consensus/AJE immortal-time bias cue extractors.

Optional later polish via **GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon / Kimi K3.1 Pro**.

Distinct from `EValueSensitivityCueExtractor / SpilloverInterferenceCueExtractor`.

## Usage

```python
from retrieval.immortal_time_bias_cues import ImmortalTimeBiasCueExtractor

cues = ImmortalTimeBiasCueExtractor().extract(
    [
        {
            "paper_id": "p1",
            "abstract": "We discuss immortal time bias and guarantee-time bias.",
        }
    ]
)
assert cues[0].flagged is True
```

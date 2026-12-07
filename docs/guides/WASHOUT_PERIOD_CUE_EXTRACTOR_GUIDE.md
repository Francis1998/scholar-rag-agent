# WashoutPeriodCueExtractor Guide

![WashoutPeriodCueExtractor](../assets/washout-period-cue-extractor.gif)

Offline evidence-methods cue extractor for washout / run-in / wash-in periods.
Never network I/O. Gap vs Elicit / Consensus / CONSORT washout reporting.

Optional later polish via **GPT-6.2 Astra / Claude Opus 5.5 / Gemini 4 Neon / Kimi K3.1 Pro**.

Distinct from `IntentionToTreatCueExtractor` and `ProtocolDeviationCueExtractor`.

## Usage

```python
from retrieval.washout_period_cues import WashoutPeriodCueExtractor

rows = WashoutPeriodCueExtractor().extract(
    [{"paper_id": "p1", "abstract": "After a washout period of 14 days."}]
)
assert rows[0].flagged is True
```

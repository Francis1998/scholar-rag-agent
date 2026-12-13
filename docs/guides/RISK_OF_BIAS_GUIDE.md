# Cochrane Risk-of-Bias Assessment Guide (RoB 2 & ROBINS-I)

`scholar-rag-agent` provides an offline, auditable **Cochrane Risk-of-Bias** module covering the two standard systematic review appraisal instruments used in Covidence, RevMan, and the `robvis` R package:

- **RoB 2** (Sterne et al., *BMJ* 2019) — 5 domains for randomized controlled trials (`low`, `some_concerns`, `high`).
- **ROBINS-I** (Sterne et al., *BMJ* 2016) — 7 domains for non-randomized studies of interventions (`low`, `moderate`, `serious`, `critical`, `no_information`).

Every appraisal derives its overall judgment deterministically using the Cochrane worst-domain rules, optionally verifies verbatim domain quotes against the stored paper text (failing closed with HTTP 422 on mismatch), tracks dual-reviewer agreement (including exact Cohen's kappa on RoB 2), supports named consensus resolutions, and exports standalone **Traffic-Light SVG plots**, **`robvis`-compatible CSV**, **Markdown**, and **JSON** with a SHA-256 `summary_digest`.

![Cochrane Risk-of-Bias offline workflow illustration](../assets/risk-of-bias.gif)

*Generated from an executed offline run of `python scripts/demo_risk_of_bias.py` against the local FastAPI application.*

## Supported Instruments & Domains

### RoB 2 (`tool=rob2`, RCTs)

| Code | Domain key | Cochrane RoB 2 domain |
| --- | --- | --- |
| D1 | `d1_randomization` | Bias arising from the randomization process |
| D2 | `d2_deviations` | Bias due to deviations from intended interventions |
| D3 | `d3_missing_data` | Bias due to missing outcome data |
| D4 | `d4_measurement` | Bias in measurement of the outcome |
| D5 | `d5_selection` | Bias in selection of the reported result |

**Overall derivation**: any `high` -> `high`; else any `some_concerns` -> `some_concerns`; else `low`. Reviewers may supply an explicit `overall_override` with a mandatory `overall_rationale`.

### ROBINS-I (`tool=robins_i`, Non-Randomized Studies)

| Code | Domain key | Cochrane ROBINS-I domain |
| --- | --- | --- |
| D1 | `d1_confounding` | Bias due to confounding |
| D2 | `d2_selection` | Bias in selection of participants into the study |
| D3 | `d3_classification` | Bias in classification of interventions |
| D4 | `d4_deviations` | Bias due to deviations from intended interventions |
| D5 | `d5_missing_data` | Bias due to missing data |
| D6 | `d6_measurement` | Bias in measurement of outcomes |
| D7 | `d7_reporting` | Bias in selection of the reported result |

**Overall derivation**: worst-domain order `critical` > `serious` > `moderate` > `low`; if no domain is `moderate` or worse and at least one is `no_information`, overall is `no_information`.

## API Workflow

### 1. Record Independent Reviewer Appraisals

```bash
curl -s -X PUT http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias/rct-cardio-01 \
  -H "Content-Type: application/json" \
  -d '{
    "tool": "rob2",
    "reviewer": "alice",
    "domains": {
      "d1_randomization": {
        "judgment": "low",
        "rationale": "Central computer randomization sequence.",
        "quote": "randomized 1:1 via a central web sequence"
      },
      "d2_deviations": {"judgment": "low", "rationale": "Double-blinded adherence > 95%."},
      "d3_missing_data": {"judgment": "low", "rationale": "Complete outcome follow-up."},
      "d4_measurement": {"judgment": "low", "rationale": "Blinded adjudication committee."},
      "d5_selection": {"judgment": "low", "rationale": "Matches registered protocol."}
    }
  }' | jq .
```

If any domain includes a `quote`, the store verifies it as an exact substring of the paper's stored title/text/chunks and rejects mismatches with HTTP 422 (`quote_not_found`).

### 2. Inspect Dual-Reviewer Agreement & Conflicts

```bash
curl -s "http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias?tool=rob2&format=json" | jq .
```

When two named reviewers appraise overlapping studies under `rob2`, `inter_rater_agreement` reports exact observed agreement, Fleiss-Cohen-Everitt Cohen's kappa, 95% CI, PABAK, and the Landis-Koch band.

### 3. Record Consensus Resolution

```bash
curl -s -X PUT http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias/rct-cardio-02/consensus \
  -H "Content-Type: application/json" \
  -d '{
    "tool": "rob2",
    "resolved_by": "lead_methodologist",
    "rationale": "Unblinded outcome scoring introduces high detection bias.",
    "domains": {
      "d1_randomization": {"judgment": "low", "rationale": "Central sequence."},
      "d2_deviations": {"judgment": "low", "rationale": "Protocol followed."},
      "d3_missing_data": {"judgment": "low", "rationale": "Complete follow-up."},
      "d4_measurement": {"judgment": "high", "rationale": "Unblinded local scoring."},
      "d5_selection": {"judgment": "low", "rationale": "Prespecified endpoint."}
    }
  }' | jq .
```

### 4. Export Traffic-Light SVG, `robvis` CSV, or Markdown

```bash
# Standalone sandboxed Traffic-Light SVG (robvis-style)
curl -s "http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias?tool=rob2&format=svg" -o rob2-traffic-light.svg

# Formula-safe CSV (compatible with R robvis::rob_traffic_light)
curl -s "http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias?tool=rob2&format=csv" -o rob2.csv

# Publication-ready Markdown table
curl -s "http://localhost:8000/collections/${COLLECTION_ID}/risk-of-bias?tool=rob2&format=markdown"
```

## Regenerating the Demo GIF

```bash
PYTHONPATH=src:. python scripts/demo_risk_of_bias.py
```

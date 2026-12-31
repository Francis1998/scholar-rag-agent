# Provider Models and Compatibility

**Reading a saved answer?** Check `generation.provider` and `generation.model_name`
in its [JSON export](EVIDENCE_HANDOFF_GUIDE.md). The requested model ID is not
a resolved backend version. Today's defaults cannot identify a past run.

**Model names checked 2026-12-22 America/Los_Angeles.** The
[OpenAI catalog](https://developers.openai.com/api/docs/models) lists
[GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra),
the repository's OpenAI default since the 2026-12-13 update.
[Claude Sonnet 5.6](https://platform.claude.com/docs/en/models/sonnet-5-6/overview)
replaces Sonnet 5.5 for Anthropic. Its [request settings](#anthropic) differ
even for text-only requests. On **2026-12-31** [Gemini Helium](#gemini-helium)
replaced Gemini 3.8 Flash for Google; [Gemini 4 Carbon and Neon](https://aistudio.google.com/docs/models)
are alternatives to it.
[Kimi K3.1 Pro](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart.md)
remains the Moonshot default; [Kimi K3.2 Flash](#kimi-k32-flash), checked
2026-12-29, is a cheaper opt-in for COST requests. See [selected defaults](#selected-defaults) and
the [router](../../src/llm/router.py): `/query` prefers configured Anthropic
for reasoning, not necessarily OpenAI. These checks involved no live inference.

## Catalog history

**Catalog review: 2026-11-19 America/Los_Angeles.** The official
[OpenAI models](https://developers.openai.com/api/docs/models),
[GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra) and
[GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) pages,
[Using GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra) guide,
[Anthropic models overview](https://platform.claude.com/docs/en/models/overview) and
[Claude Fable 5.2 page](https://platform.claude.com/docs/en/models/fable-5-2/overview),
[Gemini models](https://aistudio.google.com/docs/models),
[What's new in Gemini 4 Neon](https://aistudio.google.com/docs/whats-new-gemini-4-neon),
[Gemini pricing](https://aistudio.google.com/docs/pricing), and
[Kimi model list](https://platform.kimi.ai/docs/models) were read directly on
**2026-11-19**. This replaces the direct review of 2026-11-12. Apart from the
OpenAI default migration below, it is not a new migration or inference test;
separately dated model-specific contracts below retain their original check dates.

**Lifecycle recheck: 2026-12-06 America/Los_Angeles.** The Gemini API
[release notes](https://aistudio.google.com/docs/changelog) and
[deprecations page](https://aistudio.google.com/docs/deprecations), OpenAI's
[API changelog](https://developers.openai.com/api/docs/changelog), Anthropic's
[model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations),
and Kimi's [K3.1 Pro pricing](https://www.kimi.ai/resources/kimi-k3-1-pro-pricing)
were read directly on **2026-12-06**. Google **deprecated Gemini 4 Argon
(`gemini-4-argon`) on 2026-12-01**: from **2026-12-15** it can no longer be
selected in AI Studio, and every API request naming it is routed to
`gemini-4-carbon` at Carbon rates. No repository default, route, or example
selects Argon, so this recheck changes no runtime default; see
[Gemini 4 Argon deprecation](#gemini-4-argon-deprecation) for explicit overrides.
As of that recheck, OpenAI, Anthropic, and Kimi had listed no new general-purpose
text model since the 2026-11-19 review: OpenAI's 2026-11-24 healthcare model
configurations were Responses-only, and its updated `chat-latest` snapshot was meant for testing.
Their lifecycle changes are in the [lineup notes](#model-lineup-verified-2026-12-06).

At the November review, OpenAI positioned `gpt-6.2-astra` as its flagship
and `gpt-6.2-sol` as its everyday model. GPT-6.3 Astra has since superseded
GPT-6.2 Astra. The [lineup](#model-lineup-verified-2026-12-06) retains the
earlier IDs for interpreting saved results and explicit overrides.
In November, Anthropic generally recommended `claude-opus-5-5` and listed
**`claude-fable-5-2`** (released 2026-11-09; supersedes `claude-fable-5-1`) for
demanding reasoning and long-horizon agentic work, alongside `claude-sonnet-5-5`
and `claude-haiku-5-5`. Google's Gemini 4 family was then **Gemini 4 Carbon
(`gemini-4-carbon`)**, its strongest reasoning model; **Gemini 4 Neon
(`gemini-4-neon`)**, generally available 2026-11-18 between Hydrogen and Carbon,
with frontier-level intelligence and fast end-to-end task completion on the
paid tier only; and **Gemini 4 Hydrogen (`gemini-4-hydrogen`)**, released
2026-11-12 as the fast agentic upgrade from Gemini 3.8 Flash and succeeded by
[Gemini Helium](#gemini-helium) on 2026-12-18. Gemini 4 Argon (`gemini-4-argon`), listed on 2026-11-19 as its
efficient frontier reasoning model, is deprecated since 2026-12-01 (see above).
Kimi recommends **`kimi-k3.1-pro`** as its latest flagship
and lists `kimi-k3.1-pro-highspeed` as the optional high-speed variant.

The November update moved OpenAI from `gpt-6-astra` to `gpt-6.2-astra`;
the December 13 update moved it again to `gpt-6.3-astra`. Neither changed
endpoints, routing, budgets or the other selections (`claude-sonnet-5-5`,
`gemini-3.8-flash` for the SPEED route, and `kimi-k3.1-pro`). The
[defaults decision](#defaults-decision-for-the-2026-11-19-lineup) explains each role.
The December 22 update changed only Anthropic's default and its
[model-specific request settings](#anthropic). The December 31 update changed
only the Gemini default, to [Gemini Helium](#gemini-helium).
Other catalog alternatives, including GPT-6.2 Sol and Gemini 4 Neon, are opt-in
overrides; their offline payload pins are not live compatibility tests.
In particular, Gemini 4 long-decode and latency recommendations
are not implemented by selecting a model ID; see [Gemini limitations](#google-gemini).
Saved-run inspection requires none of these providers. The
[failed-run triage guide](FAILED_RUN_TRIAGE_GUIDE.md) demonstrates why a provider
HTTP 200 can still become a durable `ERROR`, how internal retries differ from
authorizing a new run, and why updating a model ID never repairs saved history.
Before enabling providers, use the
[executable routing preflight](MODEL_ROUTING_PREFLIGHT_GUIDE.md) to inspect
every preferred/default fallback, demonstrate why a fake default alone is not
offline, and retain synthetic fake evidence without live provider requests.

The Kimi K3.1 migration-contract check is **2026-10-24 America/Los_Angeles**:
both K3.1 variants follow the documented K3 constraints, already satisfied by
the existing `model` + `messages` request. The separate Anthropic Sonnet 5.5
migration-contract check remains
**2026-10-01 America/Los_Angeles** (2026-10-01 UTC), earlier default-model
migration guidance **2026-09-17**, and Opus 5.5 migration notes **2026-09-22**.
Explicit Sonnet 5.5 overrides retain the no-tools `between_tools` / medium-effort contract.
Later catalog reviews do not repeat or redate those migrations. Documentation
checks and existing offline HTTPX contract tests are
**not an account-entitlement check or a live inference test**. Availability,
aliases, prices, latency, and output quality can change; evaluate them for your
account and workload.

## Model Lineup Verified 2026-12-06

The **2026-12-06** lifecycle snapshot includes later updates for GPT-6.3 Astra,
Claude 5.6 and Gemini Helium and retains superseded IDs that existing overrides may name.
Prices are standard paid-tier list prices in USD per 1M input / output tokens,
as published on 2026-11-19 except for Claude 5.6 (2026-12-22), GPT-6.3 Astra
(2026-12-13), Gemini Helium (2026-12-24) and Gemini 4 Carbon and deprecated Argon
(rechecked 2026-12-06).
They are dated observations, not cost estimates for this repository's requests.

| Provider | Model ID | Official positioning | List price |
| --- | --- | --- | --- |
| [OpenAI](https://developers.openai.com/api/docs/models) | [`gpt-6.3-astra`](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | **Verified 2026-12-13.** Flagship for complex reasoning, coding, and persistent reasoning; supersedes `gpt-6.2-astra` and `gpt-6-astra`; **repository default** | $8 / $40 |
| OpenAI | [`gpt-6.2-astra`](https://developers.openai.com/api/docs/models/gpt-6.2-astra) | **New 2026-11-17.** Previous flagship; supersedes `gpt-6-astra`, superseded by `gpt-6.3-astra`, still available | $8 / $40 |
| OpenAI | [`gpt-6.2-sol`](https://developers.openai.com/api/docs/models/gpt-6.2-sol) | **New 2026-11-17.** Go-to model for everyday work, from coding to agents at scale; supersedes `gpt-6.1-sol` | $2 / $10 |
| OpenAI | `gpt-6.1-terra` | Fast, efficient visual reasoning, computer use, and writing | $1 / $5 |
| OpenAI | `gpt-6-luna` | Most efficient model for focused, high-volume work | $0.10 / $0.50 |
| OpenAI | `gpt-6-astra` | Previous flagship and repository default; superseded by `gpt-6.2-astra`, still available | $10 / $50 |
| OpenAI | `gpt-6.1-sol` | Near-Astra performance at lower cost; superseded by `gpt-6.2-sol`, still available | $2 / $10 |
| [Anthropic](https://platform.claude.com/docs/en/models/overview) | [`claude-fable-5-2`](https://platform.claude.com/docs/en/models/fable-5-2/overview) | **New 2026-11-09.** Demanding reasoning and long-horizon agentic work; 1M context, 128K output. Supersedes `claude-fable-5-1` ($10 / $50). | $8 / $40 |
| Anthropic | `claude-opus-5-6` | Recommended starting point for most workloads | $4 / $20 |
| Anthropic | [`claude-sonnet-5-6`](https://platform.claude.com/docs/en/models/sonnet-5-6/overview) | **Verified 2026-12-22.** Always-on adaptive thinking; **repository default** with low effort | $2 / $10 |
| Anthropic | `claude-sonnet-5-5` | Previous default; explicit rollback for no up-front thinking | $2 / $10 |
| Anthropic | `claude-haiku-5-5` | High-volume, latency-sensitive tasks | from $0.10 / $0.50 |
| [Google](https://aistudio.google.com/docs/models) | [`gemini-4-carbon`](https://aistudio.google.com/docs/whats-new-gemini-4-carbon) | Strongest reasoning model; thinking `low`, `medium` (default), `high`. From 2026-12-15 it also serves every request for the deprecated `gemini-4-argon` | $4 / $20 (Standard since 2026-12-01; the $2 / $10 introductory price ended 2026-11-30) |
| Google | [`gemini-4-neon`](https://aistudio.google.com/docs/whats-new-gemini-4-neon) | **New 2026-11-18.** Frontier-level intelligence with fast end-to-end task completion, between Hydrogen and Carbon; paid tier only; thinking `low`, `medium`, `high` (default), `xhigh` | $3 / $15 |
| Google | [`gemini-helium`](https://aistudio.google.com/docs/whats-new-gemini-helium) | **Verified 2026-12-31.** Speed and efficiency for high-volume work; succeeds `gemini-4-hydrogen`; free and paid tiers; thinking `minimal`, `low`, `medium`, `high` (default), `xhigh`. **repository SPEED default** [with `low` thinking](#gemini-helium) | $1.50 / $7.50 |
| Google | [`gemini-4-hydrogen`](https://aistudio.google.com/docs/whats-new-gemini-4-hydrogen) | Released 2026-11-12. Fast agentic workhorse; succeeded by `gemini-helium`, still available; thinking `low`, `medium`, `high` (default), `xhigh` | $1.50 / $7.50 |
| Google | `gemini-3.8-flash` | Stable previous-generation Flash; repository SPEED default until 2026-12-31 | $0.75 / $3.75 through 2026-12-31, then $1.50 / $7.50 |
| Google | `gemini-3.5-flash-lite` | Fastest, lowest-cost model | $0.30 / $2.50 |
| Google | `gemini-4-argon` | **Deprecated 2026-12-01.** Formerly the efficient Gemini 4 frontier reasoning model. From **2026-12-15** it can no longer be selected in AI Studio, and API requests are routed to `gemini-4-carbon` at Carbon rates with the same API schema and rate limits. Never a repository default; explicit overrides stay accepted | $4 / $20 (Carbon rates) |
| [Kimi](https://platform.kimi.ai/docs/models) | `kimi-k3.1-pro` | Flagship with a 1,048,576-token context; **repository default** | $2 / $10 |
| Kimi | [`kimi-k3.2-flash`](https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart) | **Verified 2026-12-29.** First Kimi Flash model, for high-volume and latency-sensitive work; 1,048,576-token context; reasoning effort `low`, `medium`, `high`, `xhigh`, `max` (default). [COST requests use `high`](#kimi-k32-flash) | $0.30 / $1.20 |
| Kimi | `kimi-k3.1-pro-highspeed` | Same intelligence at about 2-3x the speed | $4 / $20 |
| Kimi | `kimi-k3` | Previous-generation flagship | $3 / $15 |

OpenAI prices come from each model page. GPT-6.2 Astra and Sol charge $0.40 and
$0.10 per 1M cached input tokens and $10 and $2.50 per 1M 30-minute cache writes.
For a request with more than 272K input tokens, input and cache rates double and
output costs 1.5x for the whole request; Batch costs 50% of Standard. OpenAI
enables [prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
by default, so input in a prefix of at least 1,024 tokens can be billed at the
cache-write rate when first cached and at the cached-input rate when reused, even
though this adapter sets no caching, Batch, Flex, or background option.
Google prices come from its [pricing page](https://aistudio.google.com/docs/pricing),
and Kimi prices from its [pricing page](https://platform.kimi.ai/docs/pricing/chat).
Gemini 4 Neon's output price includes thinking tokens; it supports only implicit
context caching ($0.15 per 1M cached input tokens), and Batch and Flex cost
$1.50 / $7.50. All Gemini 4 models share one 1,048,576-token window for input,
thinking, and output. Since **2026-12-01**, Google automatically routes requests for the
deprecated `gemini-2.5-pro` to `gemini-3.8-flash` and `gemini-2.5-flash` to
`gemini-3.5-flash-lite`, at the target model's rates (`gemini-2.5-flash-lite` is not
deprecated). From **2026-12-15** it likewise serves the deprecated `gemini-4-argon` with
`gemini-4-carbon`. An explicit override naming any of these routed IDs is still
recorded as the requested `model_name`, not the model that served it; replace
such overrides deliberately. Anthropic retired `claude-sonnet-4-5-20250929` (and the
`claude-sonnet-4-5` alias) on 2026-11-30, so requests to it now fail, and its deprecated
`claude-opus-4-5-20251101` retires on 2027-01-22 (replacement `claude-opus-5-5`); neither
is a repository default. Kimi's K2 series is closed to new users and due to
retire by the end of December 2026; see the
[K2 notice](#kimi-legacy-overrides-and-retirement-notice).

### Defaults decision for the 2026-11-19 lineup

These were the decisions on **2026-11-19**, not a configuration template.
See [selected defaults](#selected-defaults) for the current OpenAI and Anthropic IDs.

| Route (provider) | Default | Why |
| --- | --- | --- |
| REASONING, used by all `/query` synthesis (Anthropic) | `claude-sonnet-5-5` (kept) | Fable 5.2 and Opus 5.5 always think (default effort `high` and `medium`) inside this adapter's fixed `max_tokens=1024`, so they are more likely to fail with `answer was truncated`. Fable 5.2 also costs 4x Sonnet 5.5 per token. Sonnet 5.5 keeps its tested `between_tools` / `medium` contract. |
| SPEED (Gemini) | `gemini-3.8-flash` (kept) | Google then recommended Hydrogen, since succeeded by [Helium](#gemini-helium), as the upgrade, but its migration checklist notes that Hydrogen defaults to `high` thinking rather than `medium`. This adapter sends no thinking level, so swapping the ID would make the SPEED route think longer at 2x the per-token price through 2026-12-31. Neon is no SPEED candidate: it is paid-tier only, defaults to `high` thinking, and costs 4x Flash's per-token price through 2026-12-31. Gemini 3.8 Flash remains a stable listed model. |
| COST (Kimi) | `kimi-k3.1-pro` (kept) | Still Kimi's flagship; the K2 retirement does not affect it. |
| DEFAULT and fallbacks (OpenAI unless configured) | `gpt-6.2-astra` (was `gpt-6-astra`) | The November flagship cost 20% less per token than its predecessor and retained Chat Completions with the same `model` + `messages` body. GPT-6.2 Sol stayed opt-in. GPT-6.3 Astra replaced this default on 2026-12-13. |

The SPEED default changed to [Gemini Helium](#gemini-helium) on 2026-12-31.
To evaluate the new models now, set explicit overrides and restart. These
commands set no credential and make no request:

```bash
export SCHOLAR_RAG_OPENAI_MODEL=gpt-6.2-sol
export SCHOLAR_RAG_GEMINI_MODEL=gemini-4-neon  # paid tier only
export SCHOLAR_RAG_ANTHROPIC_MODEL=claude-fable-5-2
```

To retain the November OpenAI default, set `SCHOLAR_RAG_OPENAI_MODEL=gpt-6.2-astra`
and restart. An older `.env` can still pin an earlier ID until you edit or
remove the line. [Compose](../../docker-compose.yml) reads the repository's
[`.env.example`](../../.env.example) directly, which now selects `gpt-6.3-astra`.
Follow the [selection and migration checklist](#selection-and-migration-checklist)
for bounded evaluation, saved provider/model evidence, and rollback.

### Gemini Helium

**Checked 2026-12-31 America/Los_Angeles.** Google released
[Gemini Helium](https://aistudio.google.com/docs/whats-new-gemini-helium)
(`gemini-helium`) on 2026-12-18 as the successor to `gemini-4-hydrogen`, at the
same $1.50 / $7.50 per 1M tokens. It is served by `generateContent`, the endpoint
this adapter uses, on the free and paid tiers.

**It is the default Gemini model since 2026-12-31.** The previous default,
`gemini-3.8-flash`, was kept while it cost half as much. Google's
[pricing page](https://aistudio.google.com/docs/pricing) ends that introductory
price on 2026-12-31: from **2027-01-01** both models cost $1.50 / $7.50. Google
describes Helium as its model for fast, high-volume work. We have not compared the
two on this adapter for latency or answer quality. To keep the old model, set it and
restart:

```bash
export SCHOLAR_RAG_GEMINI_MODEL=gemini-3.8-flash
```

The Gemini model is used only when `GEMINI_API_KEY` is set. `/query` always requests
REASONING, which goes to Anthropic when that key is set, so this default matters for
SPEED tasks and for setups where Gemini is the default or fallback provider.

A thinking level controls how much the model reasons before it answers. Thinking
tokens are billed as output and add waiting time. Helium uses `high` when a
request names no level; Gemini 3.8 Flash uses `medium`. The adapter therefore
always names a level for Helium:

| Request | Level sent for `gemini-helium` | Why |
| --- | --- | --- |
| SPEED, for example extraction suggestions with `"task_type": "speed"` | `LOW` | Google recommends it for latency-sensitive work that still needs light reasoning |
| REASONING, COST or DEFAULT, when Gemini is the fallback or default provider | `MEDIUM` | The level the previous default used, so the change of model does not also mean longer thinking inside the 60-second timeouts. Until 2026-12-31 no level was sent and Helium's `high` applied |

Other Gemini models receive no level, as before.

Limits that also apply to Helium:

- The adapter sets no output limit, so Google's default of 65,536 tokens applies.
  Longer answers end in an error, not in a partial answer.
- The 60-second HTTP timeouts and reasoning deadline are unchanged. Hard prompts can
  exceed them.
- Do not add `temperature`, `top_p` or `top_k` in a custom adapter. Helium ignores
  the first two in their valid range, and Google asks callers to remove all three.
- Saved runs record the requested model and task type, not the thinking level.

These facts come from Google's documentation and offline request tests. No live
request was made.

### Kimi K3.2 Flash

**Checked 2026-12-29 America/Los_Angeles.** Moonshot added
[Kimi K3.2 Flash](https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart)
(`kimi-k3.2-flash`) to its open platform in December 2026 for high-volume and
latency-sensitive work. It uses the same Chat Completions endpoint and
`MOONSHOT_API_KEY` as Kimi K3.1 Pro. To try it, set the model and restart:

```bash
export SCHOLAR_RAG_KIMI_MODEL=kimi-k3.2-flash
```

Its [list price](https://platform.kimi.ai/docs/pricing/chat) is $0.30 / $1.20 per 1M
input / output tokens, against $2 / $10 for Kimi K3.1 Pro. Flash always reasons
before it answers, and reasoning tokens are billed as output. A request that names
no reasoning effort gets `max`, where Moonshot says Flash tends to overthink. The
adapter therefore sets a level for the route that is meant to be cheap:

| Request | Effort sent for `kimi-k3.2-flash` | Why |
| --- | --- | --- |
| COST, for example extraction suggestions with `"task_type": "cost"` | `high` | Moonshot recommends it for everyday work as a balance of quality and waiting time |
| REASONING, SPEED or DEFAULT, when Kimi is the fallback or default provider | None, so Flash's `max` applies | These tasks do not ask for the cheapest answer |

`/query` always requests REASONING, so it is not affected. Kimi K3.1 Pro and K3
receive no effort, as before.

**The COST default stays `kimi-k3.1-pro`.** Moonshot presents Flash as a complement
to K3.1 Pro, which it still recommends for complex work, and we have not compared
their answers on this adapter. Do that with your own questions before you switch,
using the [selection and migration checklist](#selection-and-migration-checklist).

Limits that also apply to Flash:

- `temperature`, `top_p`, `n` and both penalties are fixed. Moonshot returns an error
  for any other value, so do not add them in a custom adapter.
- The 60-second HTTP timeouts and reasoning deadline are unchanged. Hard prompts at
  `max` can exceed them.
- Moonshot says Flash often writes more than asked. State the length you want in
  your question.
- Saved runs record the requested model and task type, not the reasoning effort.

These facts come from Moonshot's documentation and offline request tests. No live
request was made.

### Gemini 4 Argon deprecation

Google [deprecated `gemini-4-argon`](https://aistudio.google.com/docs/deprecations#gemini-4-models)
on 2026-12-01 and names `gemini-4-carbon` as its recommended replacement. Its
[release note](https://aistudio.google.com/docs/changelog) says that from
**2026-12-15** Argon can no longer be selected in AI Studio and every API request
to `gemini-4-argon` is routed to `gemini-4-carbon` at Carbon rates. Both share the
API schema, rate limits, and $4 / $20 Standard price, but Carbon can spend more
thinking tokens per request, which raises output spend and latency. Google points
to `gemini-4-neon` for faster responses and lower per-turn spend.

| Question | This repository |
| --- | --- |
| Does a default, route, fallback, or example select the deprecated Argon? | No. The SPEED route defaults to `gemini-helium` (see [Gemini Helium](#gemini-helium)), and neither `.env.example` nor any fallback names Argon. |
| Is the deprecated `SCHOLAR_RAG_GEMINI_MODEL=gemini-4-argon` still accepted? | Yes. Settings accept custom IDs, and the ID keeps the same `contents`-only `generateContent` body, so requests keep working through Google's routing. |
| What changes for such an override from 2026-12-15? | Carbon answers with its `medium` default thinking, because this adapter sends no `thinking_level`, output budget, or sampling field. As Carbon can think longer, these requests are more likely to hit the 60-second HTTPX timeouts and reasoning deadline, or to end in the rejected `CONTINUATION` hop. |
| What does saved provenance record for the deprecated ID? | The requested `gemini-4-argon`, not the Carbon model that served it, as for the routed `gemini-2.5-pro` and `gemini-2.5-flash` IDs above. |

To migrate an explicit override, choose one replacement, restart, and follow the
[selection and migration checklist](#selection-and-migration-checklist). Edit or
delete a matching `.env` line too: removing only the environment variable can
expose an older `.env` value. These commands set no credential and make no request:

```bash
grep -n "gemini-4-argon" .env  # find a deprecated Argon override
export SCHOLAR_RAG_GEMINI_MODEL=gemini-4-carbon  # Google's direct replacement, same price
export SCHOLAR_RAG_GEMINI_MODEL=gemini-4-neon    # or: faster, lower per-turn spend; paid tier only
unset SCHOLAR_RAG_GEMINI_MODEL                   # or: back to the gemini-helium SPEED default
```

## Selected Defaults

| Provider | Requested API model ID | Why this default |
| --- | --- | --- |
| OpenAI | `gpt-6.3-astra` | Flagship starting point in the [Using the latest model guide](https://developers.openai.com/api/docs/guides/latest-model); its [model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra) supports text Chat Completions (verified 2026-12-13). Supersedes `gpt-6.2-astra` and `gpt-6-astra` (still available) at $8 / $40; see [GPT-6.2 Astra and Sol](#gpt-62-astra-and-sol). |
| Anthropic | `claude-sonnet-5-6` | Latest Sonnet in the [catalog](https://platform.claude.com/docs/en/models/overview), at the same per-token price as 5.5. [Low effort](#anthropic) limits thinking within a shared 4,096-token budget but cannot guarantee a complete answer. |
| Google | `gemini-helium` | Google's [model for fast, high-volume work](https://aistudio.google.com/docs/models) on the SPEED route, not its strongest. The paid-tier `gemini-4-neon` stays an opt-in override (see the [2026-12-31 decision](#gemini-helium)). |
| Moonshot | `kimi-k3.1-pro` | Latest flagship in the [current catalog](https://platform.kimi.ai/docs/models). The cheaper `kimi-k3.2-flash` stays an opt-in override (see the [2026-12-29 decision](#kimi-k32-flash)). The separately dated K3.1 contract check below covers both variants' K3 parameter constraints; this catalog review changes no payload. |

The [Using GPT-6.2 guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra)
also positions `gpt-6.2-sol` for complex work at lower cost, and OpenAI's
catalog keeps `gpt-6-luna` for focused, high-volume workloads. These are provider
catalog descriptions
([6.2 Sol model page](https://developers.openai.com/api/docs/models/gpt-6.2-sol)),
not measured tradeoffs in this repository; routing is unchanged.

The [6.1 Sol model page](https://developers.openai.com/api/docs/models/gpt-6.1-sol) (superseded by 6.2 Sol),
separately reviewed **2026-10-13 America/Los_Angeles**, explicitly supports
Chat Completions **without tool calling**; use Responses
for tools. Its supported reasoning efforts are `low`, `medium`, `high`, `xhigh`
and `max`, not `none` or `minimal`. This is documentation for an optional
alternative, not an endpoint, effort, budget or default migration. No live
account or inference verification was performed.

The prior OpenAI `gpt-5.5` and Anthropic `claude-sonnet-4-6` defaults are older
available models, not claimed retired here. `gemini-3.1-pro-preview` remains a
Pro preview rather than the retained Flash choice.

Use `SCHOLAR_RAG_OPENAI_MODEL`, `SCHOLAR_RAG_ANTHROPIC_MODEL`,
`SCHOLAR_RAG_GEMINI_MODEL`, and `SCHOLAR_RAG_KIMI_MODEL` to select alternatives
without editing source. They are nonblank, whitespace-trimmed strings; see
[configuration](../CONFIGURATION.md) for precedence and credential requirements.
`SCHOLAR_RAG_DEFAULT_MODEL` remains a **provider family**, not one of these IDs.

### GPT-6.2 Astra and Sol

The [GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra) and
[GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) model pages and the
[Using GPT-6.2 migration quickstart](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra#migration-quickstart)
were checked **2026-11-19 America/Los_Angeles**. Both models take text and image
input, return text, use reasoning tokens, and share a 1,050,000-token context
window with at most 922,000 input and 128,000 output tokens. Both support Chat
Completions, Responses, and Batch; knowledge cutoffs are 2026-05-18 (Astra) and
2026-06-01 (Sol). The migration quickstart's request rules and this adapter's
behavior for both IDs:

| GPT-6.2 API rule | This adapter |
| --- | --- |
| Reasoning effort `none` is rejected; replace `none` or `minimal` with `low`, and start new integrations at `medium` | Sends no `reasoning_effort` and has no effort setting, so it can never send `none` or `minimal`; the provider's default effort applies |
| Chat Completions requests must omit `temperature`, `top_p`, `logprobs`, and `top_logprobs` | Sends none of them |
| Tool calling requires the Responses API | Sends no tools or functions, and rejects tool-call output as nonfinal |
| No Flex processing (`service_tier: "flex"`) | Sends no `service_tier`, so it never requests Flex |
| Responses appends top-level `instructions` after `input`; reusable instructions belong in a leading `developer` message for prompt caching | Uses Chat Completions with one short leading `system` instruction, so the Responses change does not apply; caching stays provider-controlled |

The request therefore stays `model` plus system and user `messages` on
`POST /v1/chat/completions`, identical to the GPT-6 Astra request it replaces.
Offline HTTPX regressions pin that exact body for the `gpt-6.3-astra` default
and a `gpt-6.2-sol` override. The adapter does not adopt Responses, tools,
multi-agent delegation, background completion windows, or `prompt_cache_options`.
Reasoning at the provider's default effort still runs inside the 60-second HTTPX
timeouts and the default 60-second reasoning deadline; a slow answer fails
explicitly instead of being retried with a larger budget. No live account or
inference verification was performed.

### Optional GPT-6.1 Terra

The [Terra model page](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
rechecked **2026-11-19 America/Los_Angeles**, names the exact ID `gpt-6.1-terra`.
It documents text/image input, text output, and both Chat Completions and
Responses, but **tool calling requires Responses**. Its reasoning efforts are
`none`, `low`, `medium` (default), `high`, `xhigh`, and `max`.
These are provider capabilities, not implemented application features or
measured speed/quality improvements.

Terra is an optional text-model selection here, not a replacement for
the `gpt-6.3-astra` default. This adapter still sends only `model` and text `messages` to
Chat Completions. It sends no reasoning-effort override and exposes no effort
setting, so Terra's documented provider default applies rather than a locally
pinned effort. Selecting its ID adds neither image input, computer use,
tool execution, Responses, nor multi-turn reasoning replay. A catalog check
does not establish this account's access or live payload compatibility.

### Kimi legacy overrides and retirement notice

The **2026-11-19 America/Los_Angeles** direct read of the
[Kimi model list](https://platform.kimi.ai/docs/models) still lists
`kimi-k2.7-code`, `kimi-k2.7-code-highspeed`, and `kimi-k2.6` under deprecated
models, and Kimi's [pricing notice](https://platform.kimi.ai/docs/pricing/chat)
covers the whole K2 series:

| Timing | Affected users/models |
| --- | --- |
| Current access restriction, starting **2026-10-31** | K2 series models are no longer available to **newly registered users**. Users registered **before November 1, 2026** can continue using them pending retirement. |
| **By the end of December 2026** | Kimi plans to retire all K2 series models; the model list expects each of the three IDs to go in late December 2026. This is not a guaranteed exact date or continued support for every historical K2 model. |

An earlier **2026-10-31 America/Los_Angeles** entry in this guide recorded a
direct catalog check. The access boundary is the registration rule above, not
that review date.

This notice does not supersede the separately recorded past discontinuations:
the original `kimi-k2` family on **2026-05-25** (the old local default was
`kimi-k2`, not a preview-suffixed ID), and `kimi-k2.5` / `moonshot-v1` on
**2026-08-31**. Do not interpret the new transition window as restored support
for those discontinued IDs or recommend them as fallbacks.

The repository already selects `kimi-k3.1-pro`; no mandatory runtime migration
is needed for that default. Inspect explicit overrides and legacy saved
configuration for K2 IDs, then use the
[K3.1 Pro quickstart](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart.md)
and the checklist below to plan a deliberate switch. The quickstart documents
account access requirements; verify them yourself without assuming a model ID
or an API key grants entitlement. `kimi-k3.1-pro-highspeed` remains optional,
not an automatic fallback. Historical saved-run model identities remain
historical evidence, not settings to rewrite.

## Selection and Migration Checklist

1. **Record the baseline.** Keep the exact currently selected provider/model ID
   and configuration source before editing. Explicit `Settings(...)` arguments
   override process environment, then `.env`, then defaults; direct adapter
   constructor arguments are independent. Changing a default does not remove a
   higher-precedence legacy override.
2. **Check access and adapter fit.** Account entitlement, current availability,
   rate limits, and pricing must be checked by the user with their provider.
   Settings validation performs no discovery or inference. Use only a model
   compatible with the existing text endpoint; a provider's vision/tool
   quickstart does not add those capabilities here.
3. **Apply one explicit override.** For an optional Terra text comparison:

   ```bash
   export SCHOLAR_RAG_OPENAI_MODEL=gpt-6.1-terra
   ```

   This command sets no credential and makes no request. Restart the application
   after a deliberate configuration change; do not put this ID in
   `SCHOLAR_RAG_DEFAULT_MODEL`. `/query` still prefers a configured Anthropic
   adapter, so an OpenAI override alone does not force API answers through Terra.
   Check the selected route before any live comparison.
4. **Evaluate a bounded, permitted sample.** First use offline configuration,
   fake, or mocked-HTTP checks for plumbing; they cannot measure model quality.
   Any live evaluation is user-run and separately authorized: start with a
   small fixed set, such as three representative text questions, using only
   data permitted for that provider. Keep the same query, scope, retrieval
   policy, and existing budgets; inspect final captured evidence for drift.
   Compare citation support, completeness, errors, and measured latency/cost,
   not catalog rankings. Do not silently enlarge budgets or retry with another
   provider to turn a failed candidate into an apparent success.
5. **Keep exact comparison evidence.** Retain baseline/candidate run IDs and
   completed frozen exports, including the captured request, source context,
   and generation's `provider` / `model_name`. Check the recorded provider rather
   than inferring it from an environment variable. The model name is the exact
   configured/requested ID, not a provider-resolved immutable snapshot.
   Use the [saved-run comparison](RUN_COMPARISON_GUIDE.md) to inspect differences;
   preserve failed-run state separately instead of treating an `ERROR` as a
   completed answer. Never put credentials or request headers in evidence.
6. **Keep or roll back explicitly.** Restore the previously recorded, still
   available ID in the configuration source that actually selected it and
   restart. Use the baseline's saved ID, not today's `gpt-6.3-astra` default:
   older runs may have requested `gpt-6.2-astra` or a custom override.
   Removing only an environment override can
   expose an older `.env` value. For Kimi, remove legacy overrides to use
   `kimi-k3.1-pro`, or select a verified available alternative; do not roll back
   to a discontinued K2 ID. No automatic migration or fallback is added.

## HTTP Payload Contracts

These are stateless, single-turn text adapters built on HTTPX. They do not
implement provider tool loops, streaming, multimodal inputs, or multi-turn
reasoning-state replay. The local-first stack recheck for this review confirms
Python 3.11+, FastAPI, Pydantic, HTTPX, SQLite, and a hand-written agent state
machine, not LangGraph. [Runtime wiring](../../src/api/dependencies.py) uses
deterministic hash embeddings, BM25, lexical reranking, and a co-mention graph;
optional spaCy can improve entity extraction but does not make these learned
semantic retrieval or scientific validation. Installing optional dependencies
alone does not enable a cross-encoder or LLM-backed HyDE in the API. Development
checks use ruff, mypy, and pytest.

Each live `generate()` call takes an owned deep snapshot of `LLMRequest` when
its coroutine starts, before its first suspension. Every HTTP attempt and the
returned citation IDs use that same snapshot, so caller edits to prompt,
context, or the citation-ID list during admission, HTTP I/O, or backoff cannot
change an in-flight invocation. The public request remains mutable and can be
reused for later invocations; creating an unawaited coroutine does not snapshot it.

All four adapters admit each HTTP attempt, including retries and failed requests,
against the per-instance sliding-minute rate limit (default 60). Transient
failures retain the same three-retry cap; exponential delays of 0.25, 0.5, and
1 second are minima. A valid `Retry-After` on HTTP `429`, `500`, `502`, `503`, or
`504` extends the wait when longer, followed by rate admission before the next
request. Transport failures and HTTP responses without a usable hint retain
the existing exponential delays.

### Retry-After and timeouts

[RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.2.3) defines
integer delay-seconds and HTTP-date hints. All three standard HTTP-date forms
are accepted as UTC; remaining time is measured when the failed response is
processed, using the local wall clock, not the response's `Date` header.
Malformed/expired hints and numeric overflow fall back to exponential backoff
without exposing header values. Valid finite hints are not capped or rounded
down. [Claude's rate-limit documentation](https://platform.claude.com/docs/en/api/rate-limits)
is one provider example; the header is not guaranteed on every retryable error.
These retry contracts were checked **2026-10-05 America/Los_Angeles**.

Backoff and admission waits count against the runner's reasoning timeout.
A hint longer than the remaining budget causes a cancelled wait and the
existing `/query` HTTP-200 `ERROR` result, not an early retry, provider failover,
or saved completed answer. Direct `adapter.generate()` callers must supply
their own async timeout for a total deadline; the HTTPX network-operation
timeout does not bound these waits. Cancellation sends no further request.
See [rate-limit scope, parsing bounds, and safety](../../SAFETY.md#provider-backoff).

### Unusable HTTP-success responses

All four live adapters require a JSON object and nonblank final answer text.
Missing/malformed answer envelopes, empty or whitespace-only text, and
thinking-only or tool-only output raise `llm.providers.ProviderResponseError`
instead of returning an empty `LLMResponse`. Invalid JSON and non-object roots
raise the same explicit error type. Valid text keeps its original whitespace,
multipart concatenation, citation IDs, and configured-model provenance.

These response errors are not retried and do not trigger another provider or
the fake adapter. Their messages identify the provider and failure category,
not raw response bodies, tool arguments, hidden thinking, credentials, or request headers.
Transport/HTTP retries remain unchanged. Explicit output/context-limit
truncation and explicit provider blocks/refusals are also rejected, even when
partial answer text is nonblank.
This does not validate factual correctness or interpret every provider stop reason.

### Malformed answer-text blocks

A selected multipart answer is rejected in full if any declared answer-text
block has missing or non-string text. OpenAI/Kimi and Claude explicitly typed
`text` blocks require a string; OpenAI-compatible implicit blocks with a `text`
field and Gemini non-thinking parts with a `text` field also require a string.
`null`, numbers, booleans, arrays, and objects are not skipped or stringified.
Otherwise a valid first block could become a misleading completed answer after
the malformed remainder was silently discarded.

The fixed diagnostic is `malformed answer text`, without provider content.
It is nonretryable and results in a durable `ERROR` run rather than grounding,
recording, or exporting a completed partial answer. Explicit block/refusal,
truncation, and nonfinal-turn diagnostics retain their precedence. Only the
selected candidate is inspected. Non-answer blocks remain ignored, valid
implicit OpenAI text stays supported, and empty string segments remain valid
when the complete answer is nonblank. This is structural validation, not a
guarantee that a well-formed response is factually correct or complete.

### Explicitly truncated answers

The adapters check the finish reason for the selected response before returning
any answer text:

| Provider | Rejected finish reason | Official contract |
| --- | --- | --- |
| OpenAI and Kimi | `choices[0].finish_reason: "length"` | [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat) and [Kimi Chat Completions](https://platform.kimi.ai/docs/api/chat) |
| Anthropic | `stop_reason: "max_tokens"` or `"model_context_window_exceeded"` | [Claude stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) |
| Gemini | `candidates[0].finishReason: "MAX_TOKENS"` | [Gemini finish reasons](https://ai.google.dev/api/generate-content#FinishReason) |

These responses raise `ProviderResponseError` with a fixed, provider-labelled
`answer was truncated` diagnostic. Partial answers, raw stop details, hidden
thinking, and credentials are not included in the error or saved as completed
answers. No retry, automatic continuation, larger-budget call, alternate
candidate, or provider fallback is attempted. A later candidate's stop reason
does not invalidate an otherwise accepted first candidate.

### Nonfinal tool and continuation output

Visible, nonblank text can be a preamble rather than a completed answer. The
following documented signals are rejected before extracting answer text,
because these adapters send no tools and cannot execute tools or resume a turn.
The tool-call and Anthropic continuation contracts were checked
**2026-10-03 America/Los_Angeles**. The Gemini `CONTINUATION` contract was checked
**2026-10-13 America/Los_Angeles**, separately from model migration contracts.

| Provider | Rejected signal | Official contract |
| --- | --- | --- |
| OpenAI | `choices[0].finish_reason` is `tool_calls` or `function_call`; or the selected message has a nonempty `tool_calls` list or a `function_call` object. | [Chat Completions](https://developers.openai.com/api/reference/resources/chat) defines tool calls and the deprecated function-call form. |
| Kimi | The same checks, inherited from the OpenAI-compatible parser. | [Kimi Chat Completions](https://platform.kimi.ai/docs/api/chat) documents `tool_calls` and submitting tool results. The deprecated `function_call` guard is inherited compatibility handling, not a claim that current Kimi models emit it. |
| Anthropic | `stop_reason` is `tool_use` or `pause_turn`; or a content block has `type: "tool_use"`. | [Claude stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) require tool results or a continuation request, respectively. |
| Gemini | `candidates[0].finishReason` is `CONTINUATION`, `MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, or `TOO_MANY_TOOL_CALLS`; or a selected candidate part contains a `functionCall` or `toolCall` object. | [Long-decode continuation](https://ai.google.dev/gemini-api/docs/generate-content/long-decode), [finish reasons](https://ai.google.dev/api/generate-content#FinishReason), [function calls](https://ai.google.dev/api/generate-content#FunctionCall), and [server tool calls](https://ai.google.dev/api/generate-content#ToolCall). |

These responses raise `ProviderResponseError` with the fixed, provider-labelled
`nonfinal tool or continuation output` diagnostic, never the preamble, continuation
token, hidden thinking, tool name/arguments, or raw stop details. A structural call still fails when a
gateway omits the finish reason or reports a normal stop. Gemini's documented
server `toolCall` requires replay in a subsequent turn, not client execution;
neither continuation path is implemented here. Thought filtering cannot hide
a call. Only the first OpenAI/Kimi choice or Gemini candidate is inspected:
there is no alternate-candidate selection or retry to obtain a final answer.

For Gemini long decode, `CONTINUATION` marks an unfinished hop; a client must
replay the original request with the candidate's `continuationToken` until a
terminal finish reason. A hop may contain partial answer text, empty text, or
only thinking. This adapter rejects the selected candidate's `CONTINUATION`
before text extraction, with or without a token, rather than returning that
hop as an answer. **Token presence alone is not a rejection signal**:
`MAX_TOKENS` can also carry a token and retains the distinct `answer was truncated`
diagnostic; streaming checkpoints can carry tokens too. This adapter implements
neither streaming nor automatic continuation.

Normal responses and legacy gateways that omit a finish reason retain their
existing text contract when no explicit truncation, nonfinal, or blocked/refusal
signal is present.
Null call fields and empty OpenAI-compatible `tool_calls` lists are not calls;
other non-text blocks are not generically rejected. Multipart concatenation,
thought exclusion, citations, configured-model provenance, routing, and rate
limits are unchanged. Other or unknown finish reasons are not exhaustively
validated; absence of a response error is not a completeness or correctness
guarantee. This is still a stateless text adapter, not a tool-loop client.

### Explicitly blocked or refused responses

Nonblank partial or refusal text is not a completed research answer when the
provider explicitly marks it as blocked. The following response contracts were
checked **2026-10-08 America/Los_Angeles**, independently of model catalogs or
migrations. These checks run before answer-text extraction.

| Provider | Rejected signal | Official contract |
| --- | --- | --- |
| OpenAI | `choices[0].finish_reason` is `content_filter`; the selected message has a nonempty `refusal` string; or a multipart content part has `type: "refusal"`. | [Chat Completions](https://developers.openai.com/api/reference/resources/chat) defines filtered output and explicit assistant refusals, including typed refusal content. |
| Kimi | The same checks, inherited from the OpenAI-compatible parser. | [Kimi Chat Completions](https://platform.kimi.ai/docs/api/chat) documents the compatible API shape; this is defensive compatibility handling, not a claim that current Kimi models emit every OpenAI refusal/filter signal. |
| Anthropic | `stop_reason` is `refusal`. | [Claude stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) identifies a declined response. This application does not adopt the documentation's retry/fallback recommendation. |
| Gemini | `candidates[0].finishReason` is `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT`, `IMAGE_RECITATION`, `ESCALATION`, or `PUP_LIMITED_DISABLED`. | [Finish reasons](https://ai.google.dev/api/generate-content#FinishReason) explicitly flag filtered candidate content, image safety/recitation, escalation filtering, or policy-disabled generation. |
| Gemini prompt feedback | A nonblank string `promptFeedback.blockReason` other than `BLOCK_REASON_UNSPECIFIED`. | [Prompt feedback](https://ai.google.dev/api/generate-content#PromptFeedback) says a set block reason means the prompt was blocked; documented reasons include `SAFETY`, `OTHER`, `BLOCKLIST`, `PROHIBITED_CONTENT`, and `IMAGE_SAFETY`. |
| Gemini safety ratings | A `safetyRatings` entry on the selected candidate or prompt feedback has boolean `blocked: true`. | [Safety ratings](https://ai.google.dev/api/generate-content#SafetyRating) explicitly identify content blocked by the rating. Probability alone is not a block. |

All of these raise `ProviderResponseError` with the fixed, provider-labelled
`response was blocked or refused` diagnostic, even when no text or candidate is
returned. Refusal strings and typed refusal parts still fail when a compatible
gateway omits the finish reason or reports a normal stop. A typed refusal part
does not need nonblank refusal text to identify a refusal.

Only the first OpenAI/Kimi choice or Gemini candidate is inspected; a later
blocked candidate cannot invalidate an accepted first candidate, and a later
valid candidate cannot replace a blocked first one. Gemini prompt feedback is
response-wide: a nonblank, non-sentinel block reason remains an explicit block
even if its string is unfamiliar or a candidate is present.

Missing/null/empty refusal fields, unspecified prompt block reasons, false
safety flags, and unknown finish reasons alone do not imply a block. Safety
flags must be boolean `true`, not truthy strings or numbers. Ordinary prose
such as "I cannot answer" is not interpreted as a refusal signal. Unblocked
responses retain whitespace, multipart concatenation, thought filtering,
citation mapping, and configured-model provenance.

The existing `/query` contract still uses HTTP 200 with `result.state: "ERROR"`
for a failed run. Inspect `state` and `error`, not just the HTTP status. The
runner journals the failure without grounding the rejected text or recording a
generation or `DONE` event;
the captured input evidence can remain, but the failed run cannot be exported
as a completed answer. Review the provider/model/output-budget configuration
before explicitly starting another run; do not treat empty, explicitly
truncated, nonfinal tool/continuation, or blocked/refused output as evidence.
No partial/blocked/refused output, continuation tokens, raw reasons/details, hidden thinking, headers, or
credentials are included in the diagnostic. No retry, provider/fake failover,
alternate candidate, continuation, or budget increase is attempted.
The Anthropic adapter requests `max_tokens=4096` for `claude-sonnet-5-6` and 1024
for every other ID; no environment setting changes this.
The offline fake and the public response schema for custom adapters are unchanged.

### OpenAI

The adapter keeps `POST https://api.openai.com/v1/chat/completions`, using the
selected `model` plus system and user messages. The
[GPT-6.2 migration quickstart](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra#migration-quickstart),
checked **2026-11-19 America/Los_Angeles**, tells Chat Completions callers to omit
`temperature`, `top_p`, `logprobs`, and `top_logprobs`, rejects reasoning effort
`none` (callers using `none` or `minimal` should move to `low`), and requires the
Responses API for tool calling, as the earlier GPT-6 Astra guide did. No sampling,
logprob, reasoning-effort, tool, or service-tier field is sent, so the default
GPT-6.3 Astra, a GPT-6.2 Sol override, and older GPT-6 IDs all receive the same
body. Keeping Chat Completions is appropriate only for this text-only adapter,
not evidence of tool support. See [GPT-6.2 Astra and Sol](#gpt-62-astra-and-sol).

### Anthropic

The adapter keeps `POST https://api.anthropic.com/v1/messages`, one user message,
`x-api-key`, `anthropic-version: 2023-06-01`, and `Content-Type: application/json`.
The output cap per attempt is **`max_tokens=4096` for `claude-sonnet-5-6`** and
`max_tokens=1024` for every other ID. The adapter sends no tools,
assistant prefill, beta headers, or sampling overrides.

The [Sonnet 5.6 migration guide](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide)
(checked **2026-12-22 America/Los_Angeles**) says that `between_tools` and
`disabled` both return HTTP 400. Adaptive thinking is always on. For this
previously non-thinking path we request `low` effort instead of the model's
default `medium`. Thinking and answer text share `max_tokens`, and the guide says to
raise it when moving from a non-thinking setup. Its low-effort example uses 20,000.
We chose 4,096 because this adapter does not stream and stops waiting after 60
seconds, so a much longer response risks a timeout. Unused tokens are not billed, but at the same price per token as 5.5 a
response can cost more because its thinking is billed as output. We omit `temperature`, `top_p`, `top_k`, and `budget_tokens`.

The adapter now selects controls by **exact API model ID**, independently of
which ID is the configured default:

| Requested ID | `thinking` | `output_config` |
| --- | --- | --- |
| `claude-sonnet-5-6` (default or explicit override) | `{"type": "adaptive"}` | `{"effort": "low"}` |
| `claude-sonnet-5-5` (explicit rollback) | `{"type": "between_tools"}` | `{"effort": "medium"}` |
| `claude-sonnet-5` (explicit rollback) | `{"type": "disabled"}` | Omitted |
| All other IDs, including `claude-fable-5-2`, `claude-opus-5-6`, `claude-haiku-5-5`, and older/custom Sonnet, Opus, and Fable IDs | Omitted | Omitted |

The [Sonnet 5.5 migration guide](https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide#turn-off-up-front-thinking)
states that `between_tools` produces only text **when no tools are sent**. It
accepts `low`, `medium`, or `high` effort without a beta header, but rejects
`xhigh`/`max` and extra thinking fields such as `budget_tokens` or `display`.
The adapter pins the compatible `medium` level explicitly instead of relying
on the model's default `high`. It does not copy the guide's larger example
budgets, increase spend limits, or introduce a configurable effort surface.
Only blocks whose `type` is `text` contribute to the normalized answer.

Neither cap is **enough for every answer**. Explicit
truncation, thinking-only output, and malformed responses still fail as described
above. There is no automatic continuation, larger-budget retry, or provider/fake
failover; transient HTTP/transport retries retain their existing bounded policy.

The [catalog](https://platform.claude.com/docs/en/models/overview) generally
recommends [Opus 5.6](https://platform.claude.com/docs/en/models/opus-5-6/overview)
and positions [Fable 5.2](https://platform.claude.com/docs/en/models/fable-5-2/overview)
for demanding work; Fable 5.2 supersedes Fable 5.1. Both use always-on adaptive thinking;
the [Opus migration guide](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide)
does not permit disabling it. The
[Fable 5.2 migration guide](https://platform.claude.com/docs/en/models/fable-5-2/migration-guide)
(checked **2026-11-12 America/Los_Angeles**) returns HTTP 400 for
`thinking: {"type": "disabled"}`, manual extended thinking, and assistant prefill,
and says to omit `temperature`, `top_p`, and `top_k`. Those IDs receive neither
Sonnet-specific control and no sampling fields.
Fable 5.2 therefore gets the same plain payload as Fable 5.1 and Opus 5.6;
changing the ID is the whole adapter-side migration. They retain the 1024-token
total budget, which thinking can consume before final answer text. Fable 5.2
defaults to `high` effort (Opus 5.6: `medium`), and Anthropic warns that a small
`max_tokens` can stop after thinking with no text; this adapter then reports
`answer was truncated` instead of raising the budget or lowering effort.
Fable 5.2 also requires 30-day data retention for the calling organization.
An arbitrary ID override is not a universal compatibility migration.
Evaluate endpoint support, account access, and budget/quality for your workload.

For rollback, set `SCHOLAR_RAG_ANTHROPIC_MODEL=claude-sonnet-5-5` and restart the
application; `Settings(anthropic_model="claude-sonnet-5-5")` or the explicit adapter
constructor work as well. To restore Sonnet 5.6, remove old overrides from both
the environment and `.env`, or set `claude-sonnet-5-6` explicitly. Existing
configuration precedence and provider routing do not change.

### Google Gemini

The adapter keeps the `v1beta/models/{model}:generateContent` endpoint and a
stateless, non-streaming `contents`/`parts` text request. Sampling overrides are
omitted, and the only generation setting is [Helium's thinking level](#gemini-helium)
on the SPEED route. Accepted answer parsing concatenates all
answer-text parts and excludes parts marked `thought: true`.

The **2026-10-13 America/Los_Angeles**
[latest-model guide](https://ai.google.dev/gemini-api/docs/latest-model) then covered
`gemini-4-argon` (deprecated since 2026-12-01), with `medium` thinking by default. Its REST
quickstart sends `model`/`input` to
`POST /v1beta/interactions`, not `generateContent`. This repository has not
migrated to that API/SDK: it still sends `contents`/`parts` and reads
`candidates` from `generateContent`. The Interactions example is not proof of
this endpoint/model combination's compatibility. The separate
[generateContent long-decode guide](https://ai.google.dev/gemini-api/docs/generate-content/long-decode)
documents Argon REST calls and a client-side continuation loop. That loop,
streaming, and Interactions background execution are not implemented here.
The new finish-reason guard rejects unfinished hops; it does not enable long decode.

Gemini 4 Carbon and Hydrogen were checked **2026-11-12** and Gemini 4 Neon **2026-11-19**
(America/Los_Angeles).
The [Hydrogen guide](https://aistudio.google.com/docs/whats-new-gemini-4-hydrogen)
says `gemini-4-hydrogen` is served by both `generateContent` and the Interactions
API. It defaults to `high` thinking, adds `xhigh`, and rejects `minimal`;
[Carbon](https://aistudio.google.com/docs/whats-new-gemini-4-carbon) defaults to
`medium` and caps at `high`, as the deprecated Argon did. The
[Neon guide](https://aistudio.google.com/docs/whats-new-gemini-4-neon) says moving
from another Gemini 4 model to `gemini-4-neon` needs no request-schema change; it
is served by `generateContent` and the Interactions API, and like Hydrogen it
defaults to `high` thinking, adds `xhigh`, and rejects `minimal`.
Google asks callers to remove `temperature`, `top_p`, and `top_k`. This adapter
sends no generation configuration for these models, so every Gemini 4 ID, Neon
included, gets no sampling values and no thinking level: each model's documented
default applies. A non-streaming REST hop holds
up to 32,768 tokens on Carbon (and Argon) and 65,536 on Hydrogen and Neon; a longer
answer ends in the `CONTINUATION` hop rejected above. Hydrogen and Neon do not
support explicit context caching, which this adapter never requests. Carbon and
Neon are paid-tier only, as Argon was, and Carbon spends more thinking tokens per
turn than Argon, which it serves from 2026-12-15. Neon's guide also warns against
prompting for raw-text JSON tool calls without declared tools, which can end in
`MALFORMED_FUNCTION_CALL`; this adapter declares no tools, sends no system
instruction, and rejects that finish reason as nonfinal output.

Google's Neon migration checklist, like the earlier Argon one, recommends client
timeouts of at least 15 minutes for hard prompts, and the Argon deprecation note
asks callers to review client timeouts before 2026-12-15; the generateContent
long-decode guide recommends a 20-minute HTTP read timeout. This repository instead retains **60-second HTTPX
network-operation timeouts** and a **60-second reasoning-phase deadline by
default**, including retries and waits. Slow Carbon or Neon overrides, and deprecated
Argon overrides that Carbon serves from 2026-12-15, can therefore time out or return an
explicit response error rather than a completed answer.
Those checks changed no timeout, output budget, thinking level, endpoint, SDK or
default. Catalog presence and offline HTTPX regressions do not establish
account entitlement, live compatibility, or workload suitability.

Credential guidance rechecked **2026-09-26 America/Los_Angeles**: the
[official API-key guide](https://ai.google.dev/gemini-api/docs/api-key) and
[latest-model REST example](https://ai.google.dev/gemini-api/docs/latest-model)
use `x-goog-api-key`; this verifies the header convention, not an unchanged
`generateContent` example. The adapter sends `GEMINI_API_KEY` in that header, never
in the URL. This retains the existing endpoint version, model selection,
payload, parsing, and retry policy while preventing URL-based credential
disclosure through HTTPX errors and newly saved run errors. Headers remain
sensitive and must not be logged.

The current API-key guide rejects **unrestricted standard keys**, while explicitly
restricted standard keys continue to work. New AI Studio keys have defaulted to
service-account-bound auth keys since **2026-05-28**. Use an auth key or a standard
key appropriately restricted for the Gemini API; the guide explains
[migration to auth keys](https://ai.google.dev/gemini-api/docs/api-key#migrate-to-auth-key).
Changing header transport neither migrates a key nor applies its restrictions,
and does not verify account/model entitlement. Configure `GEMINI_API_KEY` with a
key appropriate for your project and review its permissions.
All regression calls use mocked HTTPX transport and dummy credentials, not live
authentication. Historical error records are not rewritten or deleted:
rotate/revoke affected keys and restrict access to saved artifacts as described
in [provider credential safety](../../SAFETY.md#provider-credentials).

### Moonshot Kimi

The [Kimi quickstart](https://platform.kimi.ai/docs/get-your-api-key.md) recommends
`kimi-k3.1-pro` with `POST https://api.moonshot.ai/v1/chat/completions`. This is
now the shared default for Settings, direct construction, and routed Kimi calls.
The endpoint and `MOONSHOT_API_KEY` bearer credential are unchanged.
The quickstart also documents Responses and Messages interfaces. Those are
provider options, not additional adapters implemented here; changing a model ID
does not switch this integration away from Chat Completions.

The [model parameter reference](https://platform.kimi.ai/docs/api/models-overview.md),
checked **2026-10-24 America/Los_Angeles**, explicitly applies K3's constraints to
both `kimi-k3.1-pro` and `kimi-k3.1-pro-highspeed`:

- `thinking` is unsupported. Reasoning is always enabled; `reasoning_effort`
  supports `low`, `high`, and `max`, defaulting to `max`.
- `temperature=1.0`, `top_p=0.95`, `n=1`, and both presence/frequency penalties
  at `0` are fixed. The provider recommends not sending these fields.

The existing body contains only `model` and system/user `messages`, so no
payload correction is needed. It omits all the controls above, leaving effort
at `max`; no optional effort setting or new dependency is introduced.
Accepted responses expose only final answer `content`, never `reasoning_content`.
Multi-turn/tool use requires preserving complete assistant messages including
reasoning state; that remains outside this stateless adapter's contract.
Timeouts, rate admission, and retries are unchanged. Reasoning may still exceed
the runner's default 60-second deadline; the COST route is a static preference,
not a claim that K3.1 Pro is the cheapest model.

To preserve the previous model, set `SCHOLAR_RAG_KIMI_MODEL=kimi-k3` and restart.
For the optional high-speed variant, set
`SCHOLAR_RAG_KIMI_MODEL=kimi-k3.1-pro-highspeed`; it is not an automatic fallback.
Explicit Settings arguments win over environment, then `.env`, then defaults.
Remove old overrides or explicitly select `kimi-k3.1-pro` to adopt the new default.
Direct constructor overrides, older models, and custom IDs remain supported
configuration inputs, not account-entitlement or universal compatibility claims.
No provider key still means offline fake generation.

## Routing, Provenance, and Evidence Limits

The [saved-run bibliography handoff](SAVED_BIBLIOGRAPHY_GUIDE.md) is independent
of current provider/model selection. It uses only completed frozen citation
records and captured metadata, without any live or fake generation, DOI lookup,
or current-corpus enrichment. Exporting references is not a model migration,
metadata-verification step, or new assessment of answer quality.

Routing is unchanged: REASONING prefers Anthropic, SPEED Gemini, COST Kimi, and
DEFAULT the configured family. Missing adapters fall back to that family, then
OpenAI, then fake; HTTP errors do not cause cross-provider failover. API synthesis
always requests REASONING. These preferences are not benchmark claims that the
selected Gemini/Kimi models are always fastest or cheapest.

The optional [`min_evidence_documents`](MINIMUM_EVIDENCE_DOCUMENTS_GUIDE.md)
requirement checks final captured document counts before answer synthesis.
Insufficient built-in queries make no live or fake generation calls; sufficient
queries keep this routing and provider payload contract. Opt-in LLM-backed HyDE
is rejected explicitly, not silently replaced. The count is not a model-quality
or scientific-answerability assessment, and no runtime model ID changes are
required to use it. These dated catalog checks do not establish endpoint or
account entitlement; in particular the Gemini Interactions example is not a
live test of this adapter's retained `generateContent` endpoint.

The optional [`near_duplicate_threshold`](NEAR_DUPLICATE_COLLAPSE_GUIDE.md)
uses the existing local lexical collapser before quotas and that minimum check.
It needs no model or provider change; `/retrieve` still makes zero live or fake
generation calls. Completed queries retain the selected models, existing
endpoints, and payload budgets. Collapse is not a model-quality or scientific
equivalence judgment.

`LLMResponse.model_name` records the **configured/requested ID**, alongside the
unchanged `raw_provider`; it does not substitute a provider-reported alias or
claim a resolved immutable snapshot. Fake responses leave `model_name=None`.
Credentials and headers are not copied into normalized responses.

Offline regressions cover current defaults, settings validation and precedence,
custom IDs reaching routed payloads/URLs, mocked HTTP request/response contracts,
multipart answer extraction without thought text, and unchanged routing/fakes.
Sonnet regressions check exact model-specific controls, unchanged headers and
budget, legacy rollback, and the absence of those controls for unknown/Opus/Fable
IDs, including `claude-fable-5-2` and `claude-haiku-5-5`. Gemini 4 Carbon, Neon, and
Hydrogen overrides, and the deprecated Argon ID, on the SPEED route keep the exact
`contents`-only body, with no sampling fields or thinking level. Gemini Helium adds
exactly one field, `low` thinking, on that route and none on the others. The routed `gpt-6.3-astra` default and a
`gpt-6.2-sol` override keep the exact Chat Completions body of `model` plus
system/user `messages`, with no reasoning-effort, sampling, logprob, tool, or
service-tier field.
A real local runner using mocked HTTPX and SQLite confirms that the saved
generation model matches the requested wire ID, not a provider-reported alias.
Kimi regressions cover K3.1 Pro defaults through AppContainer for every task type,
dotenv/environment/explicit precedence, the high-speed variant, legacy `kimi-k3`
rollback and custom IDs. Exact HTTPX body/header assertions keep unsupported
thinking, fixed sampling fields, tools, and effort overrides out of requests.
Reopened SQLite events retain the accepted requested model without reasoning text,
provider-reported aliases, or credentials.
Live sampling is provider-controlled and is not guaranteed deterministic.
These offline regressions and catalog checks do not verify live authentication,
inference compatibility, performance, or answer quality. This catalog recheck
used no paid model calls or live credentials.

# Genuine long-decode calls in the current-control measurement

Four retained actor calls reach31Kcombined input/output tokens. All start during
warm-up and finish during the120-second measurement. They are excluded from the
earlier *fully contained completed-call* occupancy cohort, but their generation
does overlap measurement. Thus a zero count in that contained cohort does not
mean no near32Kdecoding occurred. The shorter contained-call median remains
7,926tokens; this catalog does not establish uniformly long contexts.

| Canonical task | Prompt | Generated | Combined | Start / finish relative to measurement, seconds |
| --- | ---: | ---: | ---: | ---: |
| #50 `fastapi_12942` | 16,776 | 15,736 | 32,512 | −292.57 / 59.02 |
| #43 `rich_3675` | 15,192 | 16,384 | 31,576 | −338.43 / 48.43 |
| #43 `rich_3675` | 27,951 | 4,561 | 32,512 | −47.88 / 64.43 |
| #129 `rich_4079` | 15,596 | 16,384 | 31,980 | −346.48 / 29.91 |

The original provider labels classify all four as actor calls. Tokenizer
preflight prompt counts match actual native usage, and the combined counts stay
within32,768. All source manifests and selected provider/LLM-request bytes are
verified. The source control retains zero full-campaign context/task errors;
that does not grade these model answers or establish retained task accuracy.

The outer ADK logger and inner provider logger independently generate call IDs.
Each selected provider call has one candidate outer-request interval and one
outer response. This temporal join is useful for locating the logged request;
it is not a verified reconstruction of the final converted native request.
The outer adapter labels two responses `MAX_TOKENS` and two `STOP`; these are
not an independent native stopping witness.

No raw prompt/output token-ID arrays are retained for these calls. Their inputs
are15.2K–28.0Ktokens, so none is an existing30Kprefill fixture. Replaying the
original outer request would need the same frozen adapter conversion and actual
tokenizer checks. Reconstructing its original late-generation KV state from the
visible response alone would not preserve guaranteed native token identity.
The separately retained controlled-retrieval BF16 tensors remain valid inputs
for the queued attention operation; this catalog does not replace those
numerical controls or expose reference/verifier content to an acting model.

See [byte-verified catalog](catalog.json) and
[reproducible source](../audit_long_context_catalog_v502_cache.py).
No actor, model, inference policy, workload selection, numerical tolerance or
quality gate changes; no model/GPU call is made by this audit.

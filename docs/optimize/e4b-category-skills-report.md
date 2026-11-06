# E4B category skills: measured results

The frozen candidate is `workflow`. Held-out confirmation: **keep**. Original reference: 1/37 and 1/37 (2.70% mean); candidate: 2/37 and 2/37 (5.41% mean). The mean difference is +2.70 percentage points on 37 qualified held-out tasks, with two fresh runs of each profile. The candidate passes the predeclared local paired rule; this is a small-sample result.

## What was measured

Original E4B QAT weights, no adapters or fine-tuning, one UUID-leased RTX 5090, 32,768 combined input/reasoning/output tokens, unchanged official ADK compactor and verifier, 180 agent minutes, 100 tool calls and 500 turns. The same immutable dependency-qualified image is used for every scored comparison. Reference controls pass 104/129; five tasks pass unchanged source and one negative control is unavailable. The primary comparison uses 98 qualified cases (61 development, 37 held out); raw scores retain all 129.

Development reference: 4/61 and 6/61 (8.20% mean); selected candidate: 10/61 and 8/61 (14.75% mean). The development difference is +6.56 percentage points (+80% relative). Development guided selection and is not independent confirmation. The final choice was frozen before held-out model feedback; no held-out trajectory informed a rewrite.

## Candidate measurements

- `compact`: 2/61 (3.28% mean); outcome `reverted`, last complete-measurement decision `revert`. Reduce output reservation from 16K to 8K with the original prompt and tools.
- `workflow`: 10/61 and 8/61 (14.75% mean); outcome `kept`, last complete-measurement decision `keep`. Use bounded official file tools and a reproduction/edit/verify workflow, without category skills.
- `skills`: 5/61 and 6/61 (9.02% mean); outcome `inconclusive`, last complete-measurement decision `inconclusive`. Add five native category skills to the same workflow and tools.
- `trace-feedback`: 6/61 and 6/61 (9.84% mean); outcome `inconclusive`, last complete-measurement decision `inconclusive`. Use trace-derived category skills and require load_skill as the first tool action.
- `composition`: 7/61 and 5/61 (9.84% mean); outcome `inconclusive`, last complete-measurement decision `inconclusive`. Test the complete routed-skill/tool-semantics package at Google-recommended temperature 1.0 / top-k 64.
- `tool-discipline`: 6/61 (9.84% mean); outcome `error`, last complete-measurement decision `promising`. Isolate explicit tool semantics and a four-tool workflow without category-skill or sampling changes.

Held-out relative change: +100.0%.
Two runs and 37 qualified held-out tasks limit precision. The configured paired threshold is not a 95% significance test. The sixth configuration has one valid sample; its repeat was interrupted with one grade unavailable, so it was not eligible for promotion. The original interrupted records and recovery attempts are preserved.

The original expected benefit of each text change was recorded as unknown, supported by recurring trace failures; no numerical gain was promised. The workflow improved both development samples. Seed/refined skills did not beat that workflow. Requiring first-call skill routing raised successful loading from 24/84 and 28/84 to 77/84 and 76/84, without a corresponding resolution gain. The combined candidate tests sampling and tool/prompt changes together; their separate contributions are not identified. The sixth configuration isolates tool semantics at original sampling without skill text.

## All-task coverage and regressions

All 129 tasks were evaluated twice per final/reference profile through the fixed disjoint 84/45 partitions. There was no fresh single 129-task campaign in this round. The combined raw mean is 7.75% for the reference and 10.85% for the workflow; these totals include development cases used for selection.

- reference: raw 8/129 and 12/129; qualified 5/98 and 7/98. These are disjoint partition totals and include selected development cases.
- candidate: raw 15/129 and 13/129; qualified 12/98 and 10/98. These are disjoint partition totals and include selected development cases.
- development regressions (passed both reference samples, failed at least one candidate sample): #95 `fastapi_9753`.
- holdout regressions (passed both reference samples, failed at least one candidate sample): none.
- development, matched-run losses in repeat 1: #114 `rich_3518`.
- development, matched-run losses in repeat 2: #95 `fastapi_9753`.
- holdout, matched-run losses in repeat 1: none.
- holdout, matched-run losses in repeat 2: none.

## Speed, power and verification

The held-out cohort takes 6.75 minutes instead of 5.17 minutes, while qualified successful tasks per hour rise from 11.60 to 17.78 (+53.3%). The workflow improves useful yield, with higher elapsed time and mean power.

- development, reference: mean complete evaluation 11.42 min after readiness; 26.27 qualified solves per complete-cohort hour; generated throughput 1100.9 tokens/s during the inference window, 799.7 tokens/s including grading; time-weighted serving power 374.9 W (run means 349.9–405.6 W); useful matrix MFU 29.93%.
- development, candidate: mean complete evaluation 13.56 min after readiness; 39.81 qualified solves per complete-cohort hour; generated throughput 1185.3 tokens/s during the inference window, 780.0 tokens/s including grading; time-weighted serving power 386.3 W (run means 363.0–429.1 W); useful matrix MFU 31.88%.
- holdout, reference: mean complete evaluation 5.17 min after readiness; 11.60 qualified solves per complete-cohort hour; generated throughput 921.6 tokens/s during the inference window, 912.9 tokens/s including grading; time-weighted serving power 320.8 W (run means 294.8–350.1 W); useful matrix MFU 18.19%.
- holdout, candidate: mean complete evaluation 6.75 min after readiness; 17.78 qualified solves per complete-cohort hour; generated throughput 921.8 tokens/s during the inference window, 914.7 tokens/s including grading; time-weighted serving power 344.7 W (run means 333.1–362.4 W); useful matrix MFU 19.47%.

Throughput is aggregate batched agent/summary generation, not isolated kernel decode or prefill. The inference window includes tool gaps; complete evaluation includes grading. Power covers serving telemetry and excludes startup and final CPU-only grading. MFU estimates useful dense-equivalent matrix work against the fixed 209.5 TFLOP/s BF16 reference; cached queries, dequantization overhead and scalar work are excluded. It is not measured hardware tensor utilization or a sustained 50% milestone.

93 CPU checks pass for the measurement foundation. The real official skill loader and native tool execution were verified, including exact edits and workspace-path rejection. The seed/refined skill-load response audit finds no errors. Official compilation/validation runs on each actual submission; frozen/reference source hashes match every compared run. Raw errors, timeouts, ungraded tasks, patches and model calls are retained.

## Limits and artifacts

These are local public training tasks with previous aggregate measurements, not unseen private competition tasks. No HTTP task has qualified outcomes, so HTTP skill accuracy cannot be established. Remaining failed reference controls are not all diagnosed as environment-only failures. Shorter skill text and sampling-only effects remain unmeasured. The tool-only configuration has one valid sample and an interrupted repeat. These are possible follow-ups with unknown benefit.

Video playback/captions were inaccessible (YouTube 429/cache miss). Research used the [author’s slides](https://docs.google.com/presentation/d/1vIauqn55WfdgJjwU0IDjvaqpv1QHhvhPaLAKdrCFAEg/htmlpresent), [GEPA paper](https://arxiv.org/abs/2507.19457) and [author’s skill-learning article](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/). This is GEPA-inspired trace-guided refinement, not a run of the GEPA package. [Google’s model card](https://huggingface.co/google/gemma-4-E4B-it#best-practices) motivates the sampling variant.

State and complete runtime evidence: `/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106`. Tracked receipts: `benchmarks/inference_records/performance/e4b_skill_accuracy_20261106/`. External paid model-API spend is $0; normal Codex usage/cost is not available from this host. No PR or remote publication was made.

## Run accounting

Six candidate configurations; 18 model runs and 1356 E4B task attempts, including the separate environment-attribution run and interrupted repeat. Unique final-profile coverage is 129 tasks across the frozen 84/45 partitions, with two complete repeats of each partition. Development stopping reason: Six configuration slots exhausted; final interrupted repeat is unscorable. Proceed with highest-ranked fully repeated eligible candidate. No numeric accuracy target was predeclared.
Outcomes: kept 1; reverted 1; inconclusive 3; errors 1; not selected 0; censored 0; deferred 0. No candidate was selected from the interrupted repeat.
Model experiments and confirmation finished after 3.66 hours, within the four-hour model-experiment limit. Final reporting is accounted for separately under the six-hour wall backstop. Initial environment qualification and baseline preparation precede this clock.

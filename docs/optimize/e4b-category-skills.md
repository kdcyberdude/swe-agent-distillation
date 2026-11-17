# E4B category skills: accuracy experiment

The goal is to improve the original Gemma 4 E4B QAT agent's task resolution using a declarative ADK submission with reusable skills. No model weights or adapters change. The competition host's tools, compactor, 32,768-token combined context, and private verifier remain unchanged. Agent time remains capped at 180 minutes, with 100 tool calls and 500 model turns.

The user authorized research, implementation, and local iteration on 2026-11-06 ("Do whatever needs to be done"). This first round is bounded to six candidate configurations, four active experiment hours, and six wall hours after the experiment baseline is established. It uses the existing single RTX 5090 UUID lease and at most 24 CPUs / 128 GiB. It does not call paid model APIs. These are experiment limits, not an ETA or a promise of optimal accuracy.

## Work and verification

1. Repair reproducible local dependency setup issues; verify with private reference controls and empty-patch controls. Preserve the original grader and report remaining failures separately.
2. Freeze a public-input-only, category-stratified development / holdout split. Canonical task numbers remain unchanged. Prior aggregate scores exist for these public tasks, so this is an optimization holdout, not a claim of an unseen benchmark.
3. Build native ADK skills and validate their loading with the official compiler. Run baseline and candidate agents under identical evaluation environments, and inspect development trajectories for reusable failure patterns.
4. Compare skills by category, refine the promising candidate, and evaluate the frozen final candidate against a fresh baseline on held-out tasks. Retain all attempts, errors, patches, calls, timings, and grading results.
5. Report raw all-task and held-out resolution, scoring coverage, regressions, elapsed time, token throughput, and serving power. A higher score caused solely by fixing the environment is not a skill gain.

## Research provenance

- Requested recording: [Beating RL With Reflection: GEPA and Optimize Anything](https://www.youtube.com/watch?v=OA-Mc60Rboo), Lakshya A. Agrawal. Direct video/caption access failed (YouTube HTTP 429); no claim of having watched the recording.
- [Author's talk slides](https://docs.google.com/presentation/d/1vIauqn55WfdgJjwU0IDjvaqpv1QHhvhPaLAKdrCFAEg/htmlpresent).
- [GEPA paper](https://arxiv.org/abs/2507.19457).
- [Automatically Learning Skills for Coding Agents](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/).

The applied ideas are reflection on execution feedback, reusable skill decomposition, category-level comparisons, complementary candidates, and selection separated from final held-out measurement. The local Codex agent proposes the text; the actual E4B checkpoint executes and is scored. Unless the GEPA package itself is used, results are described as GEPA-inspired experiments, not a GEPA optimizer run.

## Initial evidence

Before changes, the pinned organizer image passes all 78 relevant CPU harness regression tests. The prior 129-task E4B sample resolved 7 tasks (5.43%) with 120 graded; 55/129 reference-solution controls fail in that environment. Its score is historical context, not the fresh baseline for the repaired environment.

The completed setup repair passes 104/129 reference controls with no existing
package upgrades. Unchanged source passes five tasks, and one further negative
control is unavailable. The fixed primary comparison consequently uses 98 tasks
with passing references and rejected unchanged source: 61 development / 37 held
out. Raw results still include all 84 development / 45 held-out tasks. There are
93 passing CPU checks for the complete measurement foundation. See the
[environment qualification](e4b-grading-environment.md).

Historical development-only trace inspection covered 84 attempts: 19 context
rejections, 17 empty patches, and 17 cases repeating an identical command at least
three times. Representative failures include full-file reads, broad `pytest`
invocations, and blind source replacements. This supports separate tests of
output reservation, bounded file tools, and category guidance. No held-out model
trajectory was used for these hypotheses.

Runtime outputs and experiment state: `/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106/`. Reference patches and private verifier contents are never included in skill text, candidate inputs, or committed reports.

## Development measurements

The original submission's two fresh development runs resolve 6/84 and 9/84 raw
tasks, or 4/61 and 6/61 qualified regression tasks. Their qualified mean is
8.20%; the variation requires repeated comparisons and held-out confirmation.
Reducing only the output allowance from 16K to 8K resolves 4/84 raw and 2/61
qualified tasks in its exploratory run. The paired decision rejects that
standalone change. It takes 610.86 seconds after model readiness, with 385.26 W
mean sampled serving power; this finite run is not an isolated decode benchmark.

Direct checks of the selected official file tools verify bounded reading, exact
editing, new-file execution, and rejection of an outside-workspace path. The
workflow resolves 11/84 and 9/84 raw, or 10/61 and 8/61 qualified tasks in two
fresh development samples. Its qualified mean is 14.75%, versus the reference's
8.20% (+6.56 percentage points). The configured paired decision considers this
promising and requests held-out confirmation. Canonical task #95 (`fastapi_9753`)
passes both reference runs but fails the workflow repeat, so the development
gain does not establish absence of regressions. This change combines the shared
prompt, native file tools, and 8K output allowance; it is not a measured skill gain.

The workflow samples take 631.31 and 996.49 seconds after readiness and average
429.15 and 363.04 W sampled serving power. Broad public-test commands and
bounded verification timeouts occur in the long tails.

The seed skills resolve 5/61 and 6/61 qualified tasks (7/84 and 8/84 raw).
Their paired result against the reference is inconclusive; against the workflow
it is a regression. Only 24/84 and 28/84 actors actually load skills. Refined
skill bodies and explicit first-call routing increase loading to 77/84 and
76/84, but resolve 6/61 twice (8/84 raw twice). That is also inconclusive against
the reference and below the workflow. No qualified category shows a repeated
advantage over the workflow in these comparisons. HTTP remains unqualified.

The final development candidate combines the trace-derived skills, explicit
bounded-read/exact-edit semantics, a narrower four-tool selection, and Google's
recommended temperature 1.0 / top-p 0.95 / top-k 64. This is a combined
configuration test; it cannot identify the separate contribution of sampling.
Actual E4B provider requests record temperature 1.0 and 8K output / 4K thinking;
ADK request records contain top-k 64 and an earlier HTTP-body probe verifies its
forwarding. The provider telemetry's fixed parameter allowlist omits top-k.
The workflow was frozen before held-out model feedback. It resolves 2/37
qualified held-out tasks in both fresh samples, versus 1/37 twice for the original
submission (5.41% versus 2.70%, +2.70 percentage points). The predeclared paired
rule accepts this modest gain. The sixth, tool-only configuration has one valid
6/61 sample; its repeat was interrupted by its controller with one grade
unavailable and was not eligible for promotion. All original evidence remains.

The accepted source and evaluated archive are linked from the
[profile README](../../benchmarks/official_adk/profiles/e4b-skills/README.md).
The [final report](e4b-category-skills-report.md) covers all 129 tasks through the
frozen 84/45 partitions, both kinds of regression accounting, and observed speed,
power and MFU. The source uses original weights, 32K combined context and the
180-minute agent limit; no category-skill accuracy gain is claimed.

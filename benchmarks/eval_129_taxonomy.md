# Evaluation-only taxonomy for the 129 tasks

This is a coverage map for designing an **external SFT corpus**. All 129 instances in [`task_ids.json`](task_ids.json) are evaluation only. In particular, the older `resum_task_splits.json` training/validation assignment is superseded for this objective: none of those 129 instances, their reference patches, test patches, solution traces, or task-specific synthetic variants belongs in training or development validation. `#21` means the 21st entry in the canonical index, `fastapi_5077`; task numbers below always follow that index.

## Provenance and limits

I reconciled the 129 unique IDs in `task_ids.json` with the 129 records in `task_atlas/catalog.json`. The atlas generates its *primary subsystem*, edit size, edit locality, operation, and structural complexity labels from reference patch and test-patch metadata. Its *intent* and issue-shape labels are heuristics over issue text, with patch-shape fallback for intent. Therefore the taxonomy below is useful for aggregate coverage planning and **evaluation stratification**, but these per-instance labels must not be supplied as training input or used to reconstruct a held-out solution. Subsystem assignment is by the area with the most changed lines, so a task can span other areas. Structural complexity is a footprint/verification proxy, not measured model difficulty. Concerns are regex tags from title plus reference diff and are likewise unsuitable as training labels.

The atlas reports 124 strict reference calibrations and five that resolve only with excluded tests: #96 (`requests_6589`), #97 (`requests_6592`), #98 (`requests_6629`), #99 (`requests_6757`), and #111 (`rich_3472`). Keep these in the 129-task denominator, but audit the grading policy before interpreting a 100% score. It also reports finished strict runs for only 72 tasks; pooled pass rates would mix models, harnesses, and unequal run counts, so they are not a reliable difficulty ranking. The frozen focused comparison set is #1–#48; it remains a subset of evaluation, not a training split.

## Smallest useful primary hierarchy

Each task has exactly one primary subsystem. The nine broad families below are a compact curriculum taxonomy; the table after it retains the narrower subsystem and every canonical task number.

| Family | Primary subsystems | Tasks | SFT behavior to sample from **non-evaluation** sources |
| --- | --- | ---: | --- |
| FastAPI dependencies and compatibility | dependency_injection, compatibility | 37 | Trace dependency graphs, validation and type/version interactions; verify behavior across cases. |
| FastAPI routing and lifecycle | routing, application, security_auth, streaming | 18 | Trace request flow, route composition, lifecycle, auth and stream boundaries. |
| FastAPI contract surface | openapi_schema, parameters, responses, exceptions | 8 | Reconcile public API behavior, schema, error semantics and tests. |
| FastAPI docs and release | documentation, release_tooling | 4 | Make narrowly scoped documentation or release changes and verify the artifact. |
| Rich rendering and widgets | text_layout, markdown, tables, styling, panels | 25 | Reason about measurement, wrapping, markup and rendered output edge cases. |
| Rich console interaction | console, progress, prompt | 11 | Handle terminal state, live display and interactive input. |
| Rich diagnostics and highlighting | diagnostics, syntax | 12 | Reproduce and verify traceback/inspection and highlighting behavior. |
| Requests HTTP semantics | http_utils, request_response, sessions, exceptions_requests, status_codes | 10 | Exercise parsing, request/response semantics, session behavior and errors. |
| HTTP transport and connections | Requests transport; HTTPX connection_handling | 4 | Diagnose adapter, protocol and connection-lifecycle cases. |
| **Total** | 29 primary subsystems | **129** | |

## Full primary-subsystem inventory

Each number appears once. The canonical index translates every number into its original instance ID; only the five calibration exceptions above are repeated with IDs for clarity.

| Repo | Primary subsystem | Count | Canonical task numbers |
| --- | --- | ---: | --- |
| FastAPI | application | 4 | #29, #76, #77, #86 |
| FastAPI | compatibility | 12 | #24, #25, #50, #51, #54, #55, #59, #61, #67, #73, #82, #83 |
| FastAPI | dependency_injection | 25 | #5, #21, #28, #30, #31, #32, #34, #49, #52, #57, #58, #60, #62, #63, #64, #66, #68, #70, #72, #74, #78, #80, #88, #94, #95 |
| FastAPI | documentation | 3 | #9, #23, #75 |
| FastAPI | exceptions | 2 | #26, #27 |
| FastAPI | openapi_schema | 4 | #12, #13, #69, #71 |
| FastAPI | parameters | 1 | #65 |
| FastAPI | release_tooling | 1 | #89 |
| FastAPI | responses | 1 | #33 |
| FastAPI | routing | 10 | #4, #22, #53, #56, #81, #84, #90, #91, #92, #93 |
| FastAPI | security_auth | 2 | #7, #79 |
| FastAPI | streaming | 2 | #85, #87 |
| HTTPX | connection_handling | 1 | #16 |
| Requests | exceptions_requests | 1 | #98 |
| Requests | http_utils | 4 | #17, #45, #46, #96 |
| Requests | request_response | 3 | #8, #11, #48 |
| Requests | sessions | 1 | #47 |
| Requests | status_codes | 1 | #97 |
| Requests | transport | 3 | #14, #44, #99 |
| Rich | console | 7 | #19, #20, #38, #40, #42, #43, #128 |
| Rich | diagnostics | 6 | #2, #36, #37, #101, #111, #117 |
| Rich | markdown | 5 | #15, #103, #106, #110, #129 |
| Rich | panels | 1 | #116 |
| Rich | progress | 2 | #119, #121 |
| Rich | prompt | 2 | #6, #102 |
| Rich | styling | 2 | #41, #100 |
| Rich | syntax | 6 | #3, #104, #105, #108, #109, #118 |
| Rich | tables | 3 | #39, #114, #122 |
| Rich | text_layout | 14 | #1, #10, #18, #35, #107, #112, #113, #115, #120, #123, #124, #125, #126, #127 |

## Orthogonal axes that matter for SFT sampling

These are **marginal counts**, not a Cartesian product to fill. Train broad behavior with a small number of independent, clean examples per meaningful family, then increase sampling only where a separate development set and held-out aggregate evaluation show weakness.

| Axis | Distribution over 129 | Sampling implication |
| --- | --- | --- |
| Repository | FastAPI 67; Rich 48; Requests 13; HTTPX 1 | Preserve repo/API context; do not flatten all tasks into generic Python edits. |
| Language | Python 129 | No separate language curriculum is justified by this benchmark. |
| Intent | bug fix 91; feature 17; refactor 7; developer experience 4; docs 3; deprecation 2; dependency upgrade 2; tooling 1; security 1; performance 1 | Use bug repair as the default template, with targeted feature/refactor/deprecation examples where represented. |
| Issue shape | short prose 49; title only 39; PR writeup 23; repro 10; PR with repro 8 | Vary prompt detail. Title-only is especially common in Rich (26 of 48), so train investigation from sparse reports. |
| Issue localization cue | none 72; issue link 25; symbol 22; file and symbol 6; file 4 | Train repository search and hypothesis testing without assuming the issue names the target file. |
| Edit locality | one hunk 58; one file, multiple hunks 33; multiple files in one subsystem 6; cross subsystem 32 | Include both local repair and changes spanning several layers. |
| Edit operation | modification 86; one or two lines 22; insertion heavy 19; new file 1; deletion heavy 1 | Most examples can be surgical edits; a few should exercise additions/removal. |
| Reference patch size | tiny 43; small 46; medium 26; large 10; huge 4 | Sample by behavior and verification, not by matching exact patch lengths. |
| Structural complexity | easy 50; medium 44; hard 23; complex 12 | Use only as an evaluation sorting aid; it is not empirical error rate. |

The particularly demanding intersections are useful as **evaluation slices**: 35 tasks are hard/complex (#2, #7, #13, #15, #19, #22, #24, #27, #29, #30, #33, #37, #43, #53, #54, #57, #64, #66, #73, #76, #77, #81, #82, #83, #84, #85, #86, #89, #90, #92, #93, #107, #118, #120, #123); 32 cross subsystems (#2, #7, #8, #13, #15, #19, #20, #22, #26, #27, #29, #30, #37, #43, #53, #54, #57, #64, #65, #76, #77, #82, #83, #84, #85, #86, #90, #92, #93, #99, #120, #123); 39 have title-only prompts; 11 combine title-only prompts with cross-subsystem edits (#2, #15, #22, #37, #43, #76, #77, #84, #85, #86, #123). These task lists are for scoring and diagnosis only.

## What this taxonomy implies for a minimal SFT corpus

1. Start with the nine families, not 129 task-specific recipes. Create clean examples from datasets outside the 129, de-duplicate by provenance and semantic similarity, and hold out independent development examples by repository, issue family and upstream change lineage.
2. Require each training example to contain the initial issue/repository state, investigation and a verified edit, with checks that are observable in that **training** repository. Avoid adding hidden evaluation labels, reference patch details, task IDs or evaluation traces to the SFT record.
3. Use a small base allocation per family. Give extra capacity to the large FastAPI dependency/compatibility and Rich rendering families; include at least some examples for the singleton subsystems without trying to replicate their exact held-out changes. Cross-cutting issue detail and edit spread should be varied *within* families, avoiding a 9 × intent × size × issue-shape explosion.
4. For adaptive sampling, track external development loss and pass rate per family plus held-out **aggregate** pass/fail by slice. Increase the mixture weight for a weak family only when multiple independent examples support a real gap. Keep the 129 tasks out of gradient updates, candidate selection, prompt revision and per-task retry loops if they are to remain evaluation only.
5. Treat 100% on 129 as an aspiration, not a guarantee from SFT. A small held-out suite can invite overfitting through repeated tuning even without direct gradient exposure. Report the strict grader and calibration exceptions alongside any final score.

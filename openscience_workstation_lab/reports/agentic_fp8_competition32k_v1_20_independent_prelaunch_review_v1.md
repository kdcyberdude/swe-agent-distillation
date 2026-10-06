# Agentic FP8 competition32k #20 independent prelaunch review

**Decision: approved for one fresh bounded parent-admitted attempt.** `APPROVED_AGENTICFP8COMP32KV1`. Bugbot found no implementation defects in this narrowed package. No task, GPU model load, HTTP request, Docker operation or resource admission occurred during review.

## Exact candidate and changes

Canonical **#20 `rich_3777`**, run `AGENTICFP8COMP32KV120`. Candidate SHA `c8d996eabcaec0b8f849aae661210da22722c44cef966d80aaa5e1cc69423ee3`; adapter SHA `7823bd45ae0e7217624764462cf1972cad7ddac4340393910eaaf09f03ed1eb3`; archive map SHA `6a37d722f398494b730fab93bd3f57ee6f44eee8eb72a21e5f50e0eb0f3d3dd8`. All **29 live/archive pins** match. The JSON binds the candidate's exact **26-entry runtime source map** separately from the 29-entry archive map. The historical V2 adapter remains unchanged at `c87a2d8c33ccd360fb1930fffb3a2ee39098688212124dda24b41dd556102116`.

The new arm sets both server and runner context to **32768**, requests at most **16384** output tokens and uses **recent** history. The actual general context manager counts templated messages and tools through server tokenization, then requests `min(16384, 32768 - prompt_count - 256)`. Its existing 256-token margin is conservative; fewer than 512 tokens of output room rejects the request. Old historical 262k/64k-output baseline controls remain frozen and the paired comparison is explicitly unmatched.

## CPU evidence

Two author checks and the exact planned-interpreter dry run pass. Six independent checks pass across the initial run and one affected fixture rerun. The actual outer `run` performs real runner import identity, auto-tool protocol replay and 12-shard revision metadata gates, then binds TASK4's task, paths, unit, deadline, server/runner argv, budget predicate, source pins and monitor. The real inherited `execute` reaches the new 32768 server command at a mocked first `Popen` cutoff. Only temporary synthetic files were written; no process was created. Every `LOAD_GLOBAL` dependency of that inherited function resolves.

The actual context-manager/tokenizer request path was exercised with mocked server counts 10000/16384/25000/32000/32001, including tools and dynamic output room. These are synthetic control checks, not actual model/tokenizer numerical qualification. Separate faults reject changed review marker/candidate/map/hash, partial attempt artifacts, wrong lease identities/resources/MainPID, old result budgets/history, nonboolean verifier results, failed receipts, unresolved cleanup and missing verifier results.

One reviewer fixture initially copied historical `sampling=None`; actual `run_one` records the dict with three null sampling values. The failed source/stdout/stderr are retained, only the synthetic fixture was corrected, and only that affected verifier check was rerun. Read-only discovery path errors are also recorded. Implementation and frozen candidate files were not changed.

## Admission and limits

Only the parent may activate this one candidate and freshly reserve **GPUs 2/3/4, port8036 and one Docker slot**, checking aggregate CPU/RAM/GPU/disk/swap capacity and exact source/model/protocol identities. Controls retain eight CPU threads, estimated64+32 GiB host RAM, estimated21+2 GiB per GPU, 100 GiB disk free floor and a **15000+90 second** unit envelope, with a **14400-second** episode cap. The 4 GiB output quantity remains an estimate; the runtime monitor enforces free space rather than an output quota. The observed environment has no old `GRPO_LAB_EXACT_CONTEXT=1` flag; that frozen 65k-only mode is outside this arm.

Any failure is preserved and adjudicated, with no automatic retry. Actual verifier and exact owned cleanup are required before measuring an outcome. This review adds no historical first24 result and proves no FP8 32k capacity, task success, numerical parity, throughput, memory fit or training result.

[Machine-readable review](/home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/reports/agentic_fp8_competition32k_v1_20_independent_prelaunch_review_v1.json) — SHA `77350c1ffa1edf9668558eb95599ce039e6fd6c8d420311bac441cb7c08bbe70`. CPU scripts, commands, preserved failures, source audit and narrow diff are bound in its evidence map.

# Exact native admitted-token saturation

The corrected CPU audit exits0 after7.93seconds. All12regressions pass, using
the actual native observer hooks for chunked prefill, rejected drafts, stopping,
cancellation, stale state and two optimistic in-flight outputs, plus malformed
and over-budget counter rejection. Original attempt1 exits before any tests
or ledger reading because pytest is absent from the existing venv. Its source,
receipt and failure are retained. The retry uses isolated pinned pytest8.4.2
from an Alex uv cache offline; the original venv and model remain unchanged.

In the exact frozen `SpecObservedScheduler.update_from_output`, every request
adds `count` to uncredited slots on a failed/cancelled branch, or adds `q` to
useful queries and `count-q` to uncredited slots on success. Thus
`queries + non_useful_scheduled_queries` equals the sum of admitted token counts.
The MTP4 classes inherit both accounting hooks without overrides. Header/source
hashes, all old per-GPU lower/upper useful FLOPs, step counts, uncached prefill
and sampled output are checked unchanged. Uncredited slots earn no MFU and
are not a measurement of physically executed rejected GPU work.

| Physical GPU | Model | Steps exactly at8,192cap | Share of fully contained useful FLOPs |
| --- | --- | ---: | ---: |
| 0 | RTX5090 |70/991|32.49%|
| 1 | RTX5090 |106/872|47.96%|
| 2 | RTX4090 |175/600|65.64%|
| 3 | RTX4090 |201/552|73.41%|
| 4 | RTX4090 |121/741|53.02%|
| 5 | RTX5090 |91/1202|39.66%|

The cache-only V502 cohort has less cap-bound work; its4090shares are27.19–49.51%.
Different task/cache histories remain uncontrolled. These fractions establish
budget saturation, not a speedup from raising it. The best screen's4090KV peak
reaches90.45%; larger profile allocations could shrink native KV capacity or
cause preemption. The [prepared P16384 screen](../prefill16384_v502_cache/README.md)
tests one native scheduling parameter with every original guard preserved.

Authoritative [successful CPU archive](../../runs_snapshot_cache_budget_CPU_v502_v2/retention_manifest.json)
includes exact per-GPU groups and12test results. The
[original dependency failure](../../runs_snapshot_cache_budget_CPU_v502_failed1/retention_manifest.json)
remains explicit. No GPU, task quality or sustained-MFU result is created here.

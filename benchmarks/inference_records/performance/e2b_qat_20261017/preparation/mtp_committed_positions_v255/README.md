# Corrected native MTP committed-position witness

[V251](../mtp_committed_positions_v251/closed_audit.json) failed before inference
on both architectures because the adapter constructor used `config` while
native vLLM calls it with `vllm_config=...`. Both failures, complete logs,
source snapshots and partial output directories remain retained.

V255 corrects only that constructor parameter and retains its internal local
alias. The committed-position arithmetic, native hooks, model, assistant,
sampling, input, cache policy and resource bounds stay unchanged. A CPU
regression first reproduces the exact TypeError, then verifies the native
keyword and additional native constructor arguments are forwarded once.
[All38 focused checks pass](CPU_regression.json).

Both native witnesses [pass and are retained](closed_audit.json). SM120 takes
104.81s and SM89 takes86.91s including startup and shutdown. Each independently
reconciles all five responses:276 generated tokens,12,344 uncached prompt
tokens,12,615 useful target queries and58,139,378,630,656 useful matrix FLOPs.
The native async position adjustments differ59/48 and uncredited scheduled
slots differ110/92; neither changes the canonical useful totals. Those slots
are not a measurement of physically executed rejected GPU work.

The [prospective contract](prospective_contract.json) remains unchanged. Raw
acceptance is not useful work. The raw preallocated ledgers stay intact on
the artifact disk, with SHA manifests and byte-exact active records retained
under `runs_MTP_committed_positions_{sm120,sm89}_v255/outputs/`.

This qualifies native committed-position accounting only. Task quality,
graphs, DP6 throughput, power, bandwidth and useful MFU remain unqualified.
The [V253 ADK screen](../mtp_uni_w480_m120_v253/README.md) is now prepared and
queued under its separate cost and workload contract.

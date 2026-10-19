# Native profile source inspection

The read-only capture preserves the exact native image's V2 model runner,
dummy input batch and GPU worker, with original file hashes. No live source,
GPU operation or memory policy changes.

`profile_run` calls the normal target/draft dummy forward at `max_num_tokens`,
then the target sampler on selected hidden states. `InputBatch.make_dummy`
sets `logits_indices = query_start_loc[1:] - 1`, one terminal index per dummy
request. The previously retained native autoregressive proposer similarly
selects `last_hidden_states[last_token_indices]` before its draft head. Thus
a proposed explanation that both heads simply sample every prefill row is
unsupported by these source paths. Actual dummy request counts after padding
and per-phase allocation peaks were not captured here.

The P16384 startup logs show a34.47%reduction in loggedDP0KV capacity versus
P8192. This source inspection does not locate that allocation or prove wasted
memory. No profiling stage is skipped, KV byte budget overridden, memory guard
reduced or quality tolerance changed. Actual allocation/shape evidence is
required before a memory-policy candidate. The current original screen runs
to its fixed window with the unchanged capacity/preemption/error guards.

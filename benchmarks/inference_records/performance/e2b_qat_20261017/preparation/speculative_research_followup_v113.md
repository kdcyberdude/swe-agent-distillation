# Native speculation: research and evidence boundaries

The [vLLM0.30 documentation](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/)
describes target-distribution preservation subject to numerical precision and
algorithmic tests. It also explicitly allows output variation from floating
point arithmetic, batch size and unstable log probabilities. Therefore,
different answers alone do not establish degradation, and the library's
algorithmic guarantee does not qualify this QAT deployment's task accuracy.
The same page says gains depend on workload, hardware and sampling; a
successful four-call witness does not predict batch128 throughput.

[Acceptance metrics](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/acceptance_metrics/)
describe verification steps, accepted drafts and the bonus token, with optional
per-step arrays. Those counters are separate from useful post-stop emitted
tokens. Our original native V86 evidence demonstrated the length-tail
discrepancy; V110 independently reconciles post-stop positions, actual cached
tokens and sampled heads. Keep raw acceptance counters diagnostic.

V110 validates accounting for four greedy/eager requests. The proposed next
screen still needs native HTTP/CUDAgraph compatibility, real actor and summary
sampling, six-board stability, useful MFU and aggregate accuracy evidence.
Preserve the existing paired confidence-interval gate; no positive allowable
accuracy loss has been adopted. A confidence interval spanning degradation
remains inconclusive. Do not equate non-significance with equivalence.

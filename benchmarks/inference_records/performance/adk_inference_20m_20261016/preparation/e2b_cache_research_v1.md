# E2B warm-cache diagnostic

The retained stock-vLLM screen passes all 18 cold concurrent responses against
both serial controls exactly. Twelve warm repeated-history sequences differ.
The first-token common-logprob difference reaches 0.2364 before generated token
sequences diverge. The larger later logprob differences compare already
divergent continuations and do not establish cache corruption.

The cause is unresolved. The original BF16, raw text token IDs, and sticky
replica routing remain unchanged. Fast KV-sharing prefill, quantized KV,
offloading, multimodal embeddings, and Gemma speculative decoding are disabled;
reports about those features do not directly explain this result.

[vLLM 0.30 reproducibility guidance](https://docs.vllm.ai/en/v0.30.0/usage/reproducibility/)
states that default serving does not promise reproducibility and distinguishes
deterministic offline scheduling from online batch invariance.
[Issue 40896](https://github.com/vllm-project/vllm/issues/40896) records cold/warm
differences on other models and hardware, with a maintainer acknowledging the
prefix determinism limitation. This is related evidence, not a Gemma E2B fix.

[Batch invariance documentation](https://docs.vllm.ai/en/v0.30.0/features/batch_invariance/)
describes alternate deterministic kernels and a possible performance cost.
Gemma 4 is absent from its tested-model list. Enabling it would be a new
arithmetic configuration requiring its own checks; no such change is applied.

The next bounded screen uses an APC-off gold engine and a fresh APC-on engine,
each with the same 18 growing-history requests followed by a warm repeat.
The exact-token, top-five-set and 0.0005 logprob gates remain unchanged. This
local comparison must finish before selecting a prefix policy or assigning a
cause. No full functional-quality or Mirage-speed claim follows from this
diagnostic.

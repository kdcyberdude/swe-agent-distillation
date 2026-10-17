# MPK reference audit, 16 October 2026

The live upstream `mpk` branch still resolves to
`f9eb70c254acefc9f3667b2a973d0dcf25471fce`, matching the isolated pinned checkout.
The existing local SM120 superoptimizer and Gemma norm patches remain intact.
No live checkout, worker, or source pin was changed for this audit.

The [MPK branch](https://github.com/mirage-project/mirage/tree/mpk) exposes a
persistent worker/scheduler runtime and a task graph for model computation and
communication. That execution model is different from the selected generated
operations currently called inside native vLLM. A whole persistent model
megakernel is neither implemented nor qualified here.

The author's [June 2025 article](https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17)
describes device scheduling and overlap. Its published comparison uses a
39-token prompt, 512 generated tokens and no speculative decoding. Those
conditions do not match the retained 4K–26K growing tool histories, MTP4 or
the mixed 4090/5090 workstation. Its speedups are not evidence for these cases.

[Issue 325](https://github.com/mirage-project/mirage/issues/325) is a historical
roadmap, not a compatibility test. The linked
[Mirage vLLM issue](https://github.com/mirage-project/mirage/issues/342) points to
the [vLLM integration RFC](https://github.com/vllm-project/vllm/issues/22201),
which is currently closed as not planned. The RFC proposes graph translation
and attention metadata integration; it does not establish a shipped backend.
Checkbox state and an open issue do not override inspected source or tests.

The pinned source contains FP8 and speculative tasks, including SM100-specific
FP8 and MTP attention implementations. That does not establish SM89/SM120
support for the requested checkpoint. Its `linear_layer` rejects SM120;
windowed paged attention requires SM100. The model registry has no Gemma
builder. Its Qwen3 builder loads `Qwen3ForCausalLM`; it is not a builder for
this retained hybrid checkpoint (`Qwen3_5ForConditionalGeneration`, 48 linear
attention and 16 full attention layers, original block-FP8, one MTP layer).
There is no registered packed Gemma W4A16/Marlin model path. Aliasing model names
or removing architecture guards would not preserve model semantics.

The immediate milestone remains a qualified 32K vLLM configuration. The
production native controls themselves vary, so first-token cache/graph
diagnostics precede further expensive functional shards. vLLM's
[reproducibility documentation](https://docs.vllm.ai/en/stable/usage/reproducibility/)
does not promise deterministic default serving and describes batch invariance
for online serving; that explains why controls are required, not the cause of
this particular failure. No criterion was relaxed. A later persistent-model
milestone must first implement and verify the missing model and architecture
semantics, then compare identical dynamic 32K/MTP4 work end to end. Selected
operation gains cannot be relabelled as that result.

Local evidence: `python/mirage/mpk/models/*/builder.py`,
`python/mirage/mpk/persistent_kernel.py:1364–1457,2415–2473`, the original
checkpoint config, retained local patch, and `mpk_source_inventory_v1.json`.

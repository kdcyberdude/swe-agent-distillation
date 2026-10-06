"""Actual BF16 factory/loader selection and raw no-update score companions."""

from contextlib import contextmanager
import json
from types import FunctionType, SimpleNamespace

import torch

import qat_recomputed_replay_binding_v1 as nested
import qat_bf16_recomputed_policy_v2 as bf16
import gemma_tiled_efficient_training_v2 as attention
import qat_bf16_softcap_binding_v1 as softcap
from learner_suffix_discriminator_v2 import atomic_new_json

prior = nested.prior
mlp, qv_norm, rank_binding = nested.mlp, nested.qv_norm, nested.rank_binding
BACKEND, LABELS, CHECKPOINT_COUNTS = attention.NAME, nested.LABELS, nested.CHECKPOINT_COUNTS

# Keep every original topology/rotary/rank guard, replacing only its backend.
_chunked_facts = FunctionType(prior.facts.__code__,
    {**prior.facts.__globals__, "BACKEND": BACKEND})
_rank_facts = FunctionType(rank_binding.facts.__code__,
    {**rank_binding.facts.__globals__, "prior": SimpleNamespace(facts=_chunked_facts)})
_nested_facts = FunctionType(nested.facts.__code__,
    {**nested.facts.__globals__, "rank_binding": SimpleNamespace(facts=_rank_facts)})


def facts(policy):
    row = _nested_facts(policy)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    prior.require(ALL_ATTENTION_FUNCTIONS[BACKEND] is attention.tiled_attention_forward,
                  "Actual attention v2 dispatch binding differs")
    prior.require(all(p.dtype == torch.bfloat16 for p in policy.parameters()),
                  "BF16 replay requires BF16 base and adapters")
    for layer in policy.text_model.layers:
        for name in ("q_proj", "v_proj"):
            projection = getattr(layer.self_attn, name)
            if projection is not None:
                prior.require(projection._original_forward is bf16.bf16_lora_forward,
                              "BF16 adapter formula was not selected")
    row.update(factory="qat_bf16_recomputed_policy_v2", adapter_dtype="bfloat16",
        base_parameter_dtype="bfloat16", bf16_adapter_formula_selected=True,
        model_values_loaded=all(not p.is_meta for p in policy.parameters()),
        fsdp_loader="qat_bf16_recomputed_policy_v2.init_policy",
        fsdp_layout="per_layer_and_root; tied_embedding_unsharded",
        score_arithmetic="head_dtype_softcap_then_float32_log_softmax")
    return row


@contextmanager
def bind_policy_factory(resum):
    # The existing nested binding constructs via its saved original function.
    # Calling bf16.make_policy inside a patched resum factory would recurse.
    with nested.bind_policy_factory(resum):
        construct = resum.make_policy
        def selected(*args, **kwargs):
            policy = bf16.select_bf16_adapters(construct(*args, **kwargs))
            facts(policy)
            return policy
        resum.make_policy = selected
        try:
            yield
        finally:
            resum.make_policy = construct


def make_scorer(original, case, identity, output_dir, source):
    scope = dict(prior.make_scorer.__globals__, facts=facts)
    factory = FunctionType(prior.make_scorer.__code__, scope, prior.make_scorer.__name__,
                           prior.make_scorer.__defaults__, prior.make_scorer.__closure__)
    checked = factory(original, case, identity, output_dir)
    calls = {}
    head_witnesses = {}

    def score(policy, ids, positions, resum):
        prior.require(prior.replay.init_qat_fsdp2_policy is bf16.init_policy,
                      "Actual cached replay loader differs from the BF16 learner")
        selected = facts(policy)
        prior.require(selected["model_values_loaded"], "Actual score cannot use meta parameters")
        label = LABELS[len(calls)]
        witnesses = []
        def head_output(module, inputs, output):
            witnesses.append({"dtype": str(output.dtype), "shape": list(output.shape),
                              "device": str(output.device), "is_meta": output.is_meta})
        hook = policy.lm_head.register_forward_hook(head_output)
        try:
            with softcap.bind(resum):
                values = checked(policy, ids, positions, resum)
        finally:
            hook.remove()
        prior.require(witnesses and all(row["dtype"] == "torch.bfloat16" and not row["is_meta"]
                      for row in witnesses), "Actual BF16 head output witness missing")
        head_witnesses[label] = witnesses
        saved = json.loads((output_dir / f"chunked_rank_{identity['rank']}_{label}.json").read_text())
        calls[label] = {"input_ids": ids.tolist(), "action_positions": positions.tolist(),
            "actor": case["server_scores"][:len(values)], "learner": values,
            "operator_counts": saved["operator_counts"]}
        if len(calls) == 4:
            atomic_new_json(output_dir / f"bf16_policy_rank_{identity['rank']}.json", {
                "schema_version": 1, **identity, **selected,
                "status": "raw_scores_complete", "source_sha256": source,
                "raw_scores_by_label": calls, "head_output_witnesses_by_label": head_witnesses,
                "optimizer_step": False,
                "backward_measured": False, "target_context_qualified": False})
        return values

    return score

"""Select nested MLP/q/v/norm modules before the existing no-update loader."""

from contextlib import contextmanager
from types import FunctionType

import qat_chunked_replay_binding_v1 as prior
import qat_chunked_replay_binding_v2 as rank_binding
import qat_recomputed_mlp_policy_v1 as mlp
import qat_recomputed_qv_norm_policy_v1 as qv_norm

BACKEND, LABELS = prior.BACKEND, prior.LABELS
CHECKPOINT_COUNTS = {"q": 60, "v": 50, "q_norm": 60, "mlp": 60}


def facts(policy):
    row = rank_binding.facts(policy)
    layers = policy.text_model.layers
    counts = {
        "q": sum(type(l.self_attn.q_proj) is qv_norm.RecomputedLoRA for l in layers),
        "v": sum(type(l.self_attn.v_proj) is qv_norm.RecomputedLoRA for l in layers),
        "q_norm": sum(type(l.self_attn.q_norm) is qv_norm.RecomputedQNorm for l in layers),
        "mlp": sum(type(l.mlp) is mlp.RecomputedMLP for l in layers),
    }
    prior.require(counts == CHECKPOINT_COUNTS, "Nested checkpoint factory selection differs")
    row.update(factory="qat_recomputed_qv_norm_policy_v1", nested_checkpoint_module_counts=counts,
               checkpoint_scoring_mode="no_grad; nested backward not exercised")
    return row


@contextmanager
def bind_policy_factory(resum):
    with prior.bind_policy_factory(resum):
        chunked_construct = resum.make_policy

        def construct(*args, **kwargs):
            policy = chunked_construct(*args, **kwargs)
            mlp.recompute_policy_mlp(policy)
            qv_norm.recompute_policy_qv_norm(policy)
            facts(policy)
            return policy

        resum.make_policy = construct
        try:
            yield
        finally:
            resum.make_policy = chunked_construct


def make_scorer(original, case, identity, output_dir):
    scope = dict(prior.make_scorer.__globals__)
    scope["facts"] = facts
    factory = FunctionType(prior.make_scorer.__code__, scope, prior.make_scorer.__name__,
                           prior.make_scorer.__defaults__, prior.make_scorer.__closure__)
    factory.__kwdefaults__ = prior.make_scorer.__kwdefaults__
    return factory(original, case, identity, output_dir)

"""Preserve worker rank separately from the frozen v1 LoRA topology facts."""

from types import FunctionType

import qat_chunked_replay_binding_v1 as prior

BACKEND, LABELS = prior.BACKEND, prior.LABELS
bind_policy_factory = prior.bind_policy_factory


def facts(policy):
    row = prior.facts(policy)
    row["lora_rank"] = row.pop("rank")
    return row


def make_scorer(original, case, identity, output_dir):
    scope = dict(prior.make_scorer.__globals__)
    scope["facts"] = facts
    factory = FunctionType(prior.make_scorer.__code__, scope, prior.make_scorer.__name__,
                           prior.make_scorer.__defaults__, prior.make_scorer.__closure__)
    factory.__kwdefaults__ = prior.make_scorer.__kwdefaults__
    return factory(original, case, identity, output_dir)

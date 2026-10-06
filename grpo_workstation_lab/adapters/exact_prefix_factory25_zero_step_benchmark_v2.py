"""Isolated V1 API with the unchanged factory25 BF16 reduction scope enforced."""
import exact_prefix_factory25_zero_step_benchmark_v1 as previous

prepare = previous.prepare
validate_chain = previous.validate_chain
chain_schedule = previous.chain_schedule
require_replicated_head = previous.require_replicated_head
backward_round = previous.backward_round


def factory25_scope():
    """Root also uses this original context while loading/restoring checkpoint1."""
    import resum_grpo_training_native_value_v4 as learner
    return learner.full_precision_bf16_reduction()


def run(*args, **kwargs):
    with factory25_scope():
        return previous.run(*args, **kwargs)

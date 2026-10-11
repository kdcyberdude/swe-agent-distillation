"""Default-off complete resident execution callbacks for the original GRPO bind.

The caller creates the source-bound factory25 policy, raw group and canonical
GPU shards exactly as in capacity v2. This helper creates no worker or lease.
"""
from contextlib import contextmanager
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def create(torch, dist, policy, state, runtime, raw_group, store, attempt_id,
           modules, *, allocator_cap_bytes, enabled=False):
    require(enabled is True and state.policy is policy and state.runtime is runtime,
            'Root-bound actual resident policy and canonical GPU runtime required')
    require(dist.get_world_size(raw_group) == 6 and dist.get_world_size() == 6,
            'Original six-rank learner and raw transport groups')
    scheduler, cursor = modules.scheduler, modules.cursor
    gate = cursor.CohortGate(dist.PrefixStore('baseline32k_original_GRPO_full60/', store),
                             dist.get_rank(), attempt_id)
    passes = []

    def guard(target):
        require(target is policy and state.owner.active and not state.failed
                and not runtime.transport.failed and len(state.binding.entries) == 410
                and set(state.canonical) == set(range(60)),
                'Original complete410 projection bindings/all60 canonical shards')
        rows = scheduler.trainable_rows(policy, torch)
        require(len(rows) == 220 and all(p.device.type == 'cuda' for _, p, _ in rows),
                'All220 stable replicated BF16 adapter objects stay on CUDA')
        require(all(modules.transport.identity(value) == stamp
                    for value, stamp in state.canonical.values()),
                'Immutable source-bound canonical GPU shard identities')
        require(not runtime.transport.rows and runtime.transport.replacement is None,
                'Resident passes begin only after prior raw slots retired')

    @contextmanager
    def execution(target):
        guard(target)
        backward = torch.is_grad_enabled()
        weights = scheduler.new_pass(cursor, runtime.transport, gate, enabled=True)
        runtime.weights = weights
        began = len(runtime.transport.collectives)
        with modules.unused_kv.binding(policy, enabled=True), \
                modules.norm_storage.binding(policy, torch, modules.original_norm, enabled=True), \
                modules.capacity.attention_binding(torch, modules.original_attention,
                    modules.attention_registry, modules.attention) as (core, calls), \
                scheduler.scope(policy, torch, modules.grouped_forward, state.function,
                    runtime.transport, weights, enabled=True) as checkpoint:
            yield
            completed = checkpoint.complete(backward=backward)
        expected = 120 if backward else 60
        require(len(runtime.transport.collectives) - began == expected,
                'Every actual full60 forward/backward raw gather retained')
        if backward:
            require(calls['backward'] == {'local': 50, 'global': 10},
                    'All original local/global attention input VJPs complete')
        passes.append(dict(index=len(passes), backward=backward, raw_gathers=expected,
                           **completed, attention_calls=calls, attention_ledger=dict(core.ledger)))
        guard(target)

    fingerprints = modules.sentinels.build(torch, dist, policy, state.owner,
        state.binding, runtime.transport.layout, state.canonical, raw_group,
        allocator_cap_bytes=allocator_cap_bytes, enabled=True)

    def gradient_mean_allreduce(target):
        guard(target)
        return scheduler.mean_allreduce(torch, dist, policy, enabled=True)

    return SimpleNamespace(execution=execution, guard=guard,
                           frozen_fingerprints=fingerprints,
                           gradient_mean_allreduce=gradient_mean_allreduce,
                           completed_passes=passes,
                           numerical_qualified=False, training_quality_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"dispatch_admitted":false}')

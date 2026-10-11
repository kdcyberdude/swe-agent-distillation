"""Root-supplied capacity-v2 setup at the original learner factory API.

No framework import or admission is provided. The original update initializes
its default NCCL group before calling these make_policy/init_policy callbacks.
"""
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def create(torch, dist, fully_shard, native_factory, original_initializer, native,
           modules, *, allocator_cap_bytes, attempt_id, enabled=False):
    require(enabled is True and 0 < allocator_cap_bytes <= 22 * 2**30,
            'Root-bound original six-rank resident factory only')
    live = SimpleNamespace(policy=None, state=None, runtime=None, callbacks=None,
                           raw_group=None, closed=False)
    replicated_init = modules.scheduler.ignored_init(original_initializer, fully_shard,
                                                     enabled=True)

    def make_policy(base):
        require(live.policy is None and dist.is_initialized() and dist.get_world_size() == 6,
                'One original factory construction after six-rank NCCL startup')
        native.disable_native_marlin_cpu_mirror()
        live.policy = native_factory.make_policy(base)
        live.state = modules.bootstrap.install_meta(live.policy, torch, native,
            modules.decode.decode_weight, torch.device('cuda', dist.get_rank()), enabled=True)
        return live.policy

    def init_policy(policy, base):
        require(policy is live.policy and live.runtime is None,
                'Original meta policy enters initializer once')
        policy, mesh = replicated_init(policy, base)
        require(policy is live.policy and mesh.size() == 6
                and policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                'Original initializer and tied head preserved')
        rows = modules.scheduler.trainable_rows(policy, torch)
        require(len(rows) == 220 and all(p.device.type == 'cuda' for _, p, _ in rows),
                'All220 original replicated adapter objects materialized')
        policy._get_fsdp_state()._lazy_init()
        live.raw_group = dist.new_group(ranks=list(range(6)), backend='nccl',
                                        timeout=timedelta(seconds=120))
        store = dist.distributed_c10d._get_default_store()
        live.runtime = modules.bootstrap.after_native_fsdp(live.state, dist, live.raw_group,
            store, attempt_id, modules.cursor, modules.transport,
            allocator_cap_bytes=allocator_cap_bytes, enabled=True)
        live.callbacks = modules.resident.create(torch, dist, policy, live.state, live.runtime,
            live.raw_group, store, attempt_id, modules,
            allocator_cap_bytes=allocator_cap_bytes, enabled=True)
        live.callbacks.guard(policy)
        return policy, mesh

    def guard(policy):
        require(live.callbacks is not None and not live.closed,
                'Actual initialized resident factory required')
        live.callbacks.guard(policy)

    @contextmanager
    def execution(policy):
        guard(policy)
        with live.callbacks.execution(policy):
            yield

    def fingerprints(policy):
        guard(policy)
        return live.callbacks.frozen_fingerprints(policy)

    def mean_allreduce(policy):
        guard(policy)
        return live.callbacks.gradient_mean_allreduce(policy)

    def close():
        if live.runtime is None or live.closed:
            return
        if live.state.failed or live.runtime.transport.failed:
            return  # Failed raw storage remains owned until process teardown.
        guard(live.policy)
        live.runtime.drain.drain_FSDP()
        require(not live.runtime.transport.rows
                and all(slot['state'] == 'RETIRED' for slot in live.runtime.transport.buffers),
                'Retire successful raw owner before default-group shutdown')
        live.state.owner.close()
        live.runtime.transport.buffers.clear()
        live.runtime.transport.canonical.clear()
        live.state.canonical.clear()
        dist.destroy_process_group(live.raw_group)
        live.closed = True

    return SimpleNamespace(make_policy=make_policy, init_policy=init_policy,
        guard=guard, execution=execution, frozen_fingerprints=fingerprints,
        gradient_mean_allreduce=mean_allreduce, close=close, live=live,
        numerical_qualified=False, training_quality_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"dispatch_admitted":false}')

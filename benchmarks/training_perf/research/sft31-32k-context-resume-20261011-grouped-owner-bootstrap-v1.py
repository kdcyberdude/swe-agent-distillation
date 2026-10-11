"""Default-off native meta/bootstrap seams for the group56..59 operation.

No process launch, framework import, model construction or admission is supplied.
Root retains its original selector, materialization and FSDP construction.
"""
import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FAILED_BOOTSTRAPS = []
PINS = {
    'original': ('sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py',
                 '4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98'),
    'shards': ('sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py',
               '3200c63e0994684f10ecf0f8b200892621196156284910e3f2515e2e61eb436e'),
    'drain': ('sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py',
              'd5640c8f91029939c1a27f91bdf1b32a56ec3be84d78555dc08911d6c34a6edb'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name):
    filename, expected = PINS[name]
    path = HERE / filename
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Exact native bootstrap source ' + name)
    spec = importlib.util.spec_from_file_location('group32k_bootstrap_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_meta(policy, torch, native, decode_weight, device, *, enabled=False):
    require(enabled is True, 'Default-off fresh native meta bootstrap')
    original = pinned('original')
    def no_runtime_host_load(*args):
        raise ValueError('Original weights may load only through canonical setup shard loader')
    owner = original.RawOwner(torch, native, decode_weight, no_runtime_host_load,
        device, 3885170688, root_admitted=True)
    binding = original.install_into_meta_policy(policy, owner)
    functions = {inspect.getclosurevars(module.forward.__func__).nonlocals.get('function')
                 for module, _, _, _ in binding.entries}
    require(len(functions) == 1, 'One actual native OwnerFixedBase closure')
    function = functions.pop()
    require(function.__name__ == 'OwnerFixedBase', 'Actual original private class')
    return SimpleNamespace(policy=policy, owner=owner, binding=binding, function=function,
                           canonical={}, runtime=None, failed=False)


def after_native_fsdp(state, dist, raw_group, store, attempt, cursor_module,
                      transport_module, *, allocator_cap_bytes, enabled=False):
    """Root calls after unchanged FSDP construction AND native lazy setup.

    cursor_module/transport_module are the exact packet-pinned modules. Loading
    them and checking their pins belongs to root's held worker composition.
    """
    require(enabled is True and not state.failed and state.runtime is None and not state.canonical,
            'One default-off native setup, no resumed or converted old owner')
    owner, policy = state.owner, state.policy
    require(type(owner).__name__ == 'RawOwner' and owner.active and not owner.raw_items,
            'Fresh original class, never an existing two-buffer owner')
    require(dist.get_world_size(raw_group) == 6 and dist.get_rank(raw_group) in range(6),
            'Root-created six-rank NCCL raw group with retained external timeout')
    require(len(policy._get_fsdp_state()._state_ctx.all_states) == 61,
            'Root must complete genuine native FSDP lazy setup before this seam')
    require(all(type(layer.mlp).__name__ == 'RecomputedMLP'
                and 'forward' not in layer.mlp.__dict__
                and not hasattr(layer.mlp, '_gate_up_base_cache') for layer in policy.text_model.layers),
            'Fresh original nested MLP checkpoint; skip bypass/cache installers')
    shards = pinned('shards')
    layout = shards.layer_layout(owner.shapes)
    rank = dist.get_rank(raw_group)
    try:
        for layer, item in layout.items():
            value = shards.load_local_shard(owner.torch, item, rank, owner.device)
            state.canonical[layer] = (value, transport_module.identity(value))
        require(sum(value.numel() for value, _ in state.canonical.values()) == shards.LOCAL_BYTES,
                'All60 original rank shards resident before any group window')
        # Reuse its exact existing drain implementation; do NOT install its old
        # monotonic layer or VJP wrappers or invoke its old completion ledger.
        protocol = pinned('drain').LayerProtocol(policy, owner, state.binding.entries, owner.torch, dist)
        transport = transport_module.GPUTransport(owner.torch, dist, owner, layout,
            state.canonical, raw_group, protocol.drain_FSDP,
            allocator_cap_bytes=allocator_cap_bytes, enabled=True)
        gate = cursor_module.CohortGate(store, rank, attempt)
        weights = cursor_module.GroupWeights(transport, gate, groups=(56,), enabled=True)
        state.runtime = SimpleNamespace(transport=transport, weights=weights, drain=protocol)
        return state.runtime
    except BaseException:
        state.failed = True
        FAILED_BOOTSTRAPS.append(state)
        # Retain partial CUDA allocations until the root controller tears down
        # this bounded process; never offer retry/reuse after partial setup.
        raise


if __name__ == '__main__':
    print('{"default_off":true,"dispatch":false,"GPU_calls":0,"full_training_bound":false}')

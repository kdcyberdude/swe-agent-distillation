"""HELD shared-host MLP cache caller; no worker, admission or registry change.

The caller owns factory/backward scopes and the explicit pre-Step check. It
must retain sealed backing until policies and saved CPU tensors have gone.
The uncached shared-host factory is returned separately and has no inherited
32k capacity. The working original factory25 long path remains outside this
leaf; the cached factory also lacks full144/capacity/runtime qualification.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace

import BASE_shared_host_backward_comparison_v1 as comparison
import qat_actor_eager_native_norm_forward_v2 as norm
import qat_actor_native_marlin_linear_v4 as native
import qat_bf16_recomputed_policy_v25_shared_host_frozen_v1 as original
import qat_native_marlin_shared_host_mlp_dense_cache_v1 as leaf

for module, digest in ((norm, '9f136a50c0e724533605bf42a418f2a7d887402d7a4b06038ccf31d2c7de748e'),
        (original, '58fe7b2d036036107e56f61237efeb1a73044eb7b9ecc7947ae440b5cb2a5154'),
        (leaf, '7199454b885e277d6bb548f4c4123d45c25e537e4b54b90a7a2953a699df4deb')):
    leaf.require(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
        'Exact reviewed shared-host/norm/cache source required')

_NORM_CLEAR = native.clear_native_marlin_gpu_cache
_ACTIVE = None


def setup_shared_host_mlp_cache(dense_provider, prepared_provider, backing_owner, backing_identity):
    base = original.setup_shared_host_backing(dense_provider, prepared_provider, backing_owner)
    cache = leaf.MLPDenseCache(backing_identity)
    vjp = leaf.make_mlp_cached_native_vjp(cache)

    def make_policy(checkpoint):
        policy = base.make_policy(checkpoint)
        selected = original.selected_targets(policy)
        mlp = [module for module, spec in selected.values() if leaf._MLP.fullmatch(spec['stem'])]
        leaf.require(len(mlp) == 180, 'Only original three MLP projections in each of60 layers')
        forward = FunctionType(native._native_linear_forward.__code__, {**native.__dict__,
            'native_marlin_fixed_base': lambda x, w, s: vjp.apply(x, w, s, prepared_provider)},
            argdefs=native._native_linear_forward.__defaults__)
        for module in mlp:
            module.forward = MethodType(forward, module)
        return policy

    factory = SimpleNamespace(**{**vars(base), 'make_policy': make_policy,
        'profile': 'HELD_shared_host_factory25_lazy_MLP_dense_cache_v1',
        'production_admission': False, 'actual_byte_gradient_capacity_or_speed_qualified': False})
    return SimpleNamespace(factory=factory, uncached_shared_host_factory=base, cache=cache)


@contextmanager
def backward_scope(storage, observer):
    """Bind the existing norm clear alias only while original backward executes."""
    global _ACTIVE
    leaf.require(_ACTIVE is None and storage.cache.empty()
        and norm.clear_native_marlin_gpu_cache is _NORM_CLEAR
        and native.clear_native_marlin_gpu_cache is _NORM_CLEAR,
        'One empty-cache scope and exact original clear alias required')
    leaf.require(type(observer) is comparison.PreparedObserver and 'scope' not in vars(observer)
        and observer.profile is None, 'Exact inactive original shared profiler required')
    saved_scope = observer.scope

    def clear_at_norm():
        storage.cache.clear()
        return _NORM_CLEAR()

    @contextmanager
    def profiler_scope(*args, **kwargs):
        try:
            with saved_scope(*args, **kwargs) as profile:
                yield profile
        finally:
            storage.cache.clear()

    _ACTIVE = storage
    norm.clear_native_marlin_gpu_cache = clear_at_norm
    observer.scope = profiler_scope
    try:
        yield
    finally:
        aliases_owned = norm.clear_native_marlin_gpu_cache is clear_at_norm and observer.scope is profiler_scope
        try:
            storage.cache.clear()
        finally:
            norm.clear_native_marlin_gpu_cache = _NORM_CLEAR
            del observer.scope
            _ACTIVE = None
        leaf.require(aliases_owned and observer.profile is None and storage.cache.empty(),
            'Original profiler must close and dense cache must empty before Step')


def clear_before_step(storage):
    storage.cache.clear()
    leaf.require(_ACTIVE is None and storage.cache.empty()
        and norm.clear_native_marlin_gpu_cache is _NORM_CLEAR
        and native.clear_native_marlin_gpu_cache is _NORM_CLEAR,
        'Explicit empty cache and restored actual norm alias required before Step')


@contextmanager
def factory_scope(storage):
    try:
        yield storage.factory
    finally:
        try:
            clear_before_step(storage)
        finally:
            native.clear_native_marlin_caches()

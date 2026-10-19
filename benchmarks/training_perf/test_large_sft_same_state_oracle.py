import copy
import inspect
import math

import pytest

from benchmarks.training_perf import large_sft_same_state_oracle as module


def metadata(rank=3, layer=10):
    source, digest = {'source':'b'*64}, 'a'*64
    plan = dict(mode='same_state_diagnostic', diagnostic_initial_adapter_sha256=digest,
        source_sha256=source, diagnostic_seed=7, diagnostic_attention_captures=module.diagnostic.CAPTURE_POINTS,
        operation=dict(actual_tokens=[32140,32101,32212,32142,32078,32157]))
    rng = {'CPU':'c'*64, 'CUDA':'d'*64}
    initial = dict(rank=rank, initial_adapter_match=True, initial_adapter_sha256=digest,
        source_sha256=source, CPU_RNG_sha256=rng['CPU'], CUDA_RNG_sha256=rng['CUDA'])
    summary = dict(rank=rank, diagnostic_complete=True, optimizer_steps=0, measured_updates=0,
        seed=7, rng_unchanged=True, rng_before=rng, rng_after=dict(rng), captured_layers=[layer],
        initial_adapter_sha256=digest, final_adapter_sha256=digest)
    dim,kv = (512,4) if layer == 59 else (256,16)
    total = plan['operation']['actual_tokens'][rank]
    shapes = dict(Q=[1,32,total,dim], K=[1,kv,total,dim], V=[1,kv,total,dim], gO=[1,total,32,dim])
    manifest = dict(rank=rank, layer=layer, initial_adapter_sha256=digest, source_sha256=source,
        window=None if layer == 59 else 1024, scale=1.0, dropout=0.0,
        stage='Immediately before actual same-state core.vjp', tensors={})
    for name,shape in shapes.items():
        manifest['tensors'][name] = dict(shape=shape, dtype='torch.bfloat16',
            stride=[math.prod(shape[1:]),math.prod(shape[2:]),shape[3],1], logical_bytes=2*math.prod(shape))
    return manifest, initial, summary, plan, rank, layer


@pytest.mark.parametrize('rank,layer',module.diagnostic.CAPTURE_POINTS)
def test_capture_geometry_and_state(rank,layer):
    window, total, kv = module.validate_capture(*metadata(rank,layer))
    assert total == metadata(rank,layer)[3]['operation']['actual_tokens'][rank]
    assert (window,kv) == ((None,4) if layer == 59 else (1024,16))


@pytest.mark.parametrize('failure',['rng','checkpoint','shape','update','capture_source','initial_rng'])
def test_capture_mismatch_fails(failure):
    args = copy.deepcopy(metadata())
    if failure == 'rng': args[2]['rng_after']['CPU'] = 'changed'
    elif failure == 'checkpoint': args[0]['initial_adapter_sha256'] = 'changed'
    elif failure == 'shape': args[0]['tensors']['Q']['shape'][2] += 1
    elif failure == 'update': args[2]['optimizer_steps'] = 1
    elif failure == 'capture_source': args[0]['source_sha256'] = {}
    else: args[1]['CPU_RNG_sha256'] = 'changed'
    with pytest.raises(ValueError): module.validate_capture(*args)


def test_oracle_math_and_policy_remain_unchanged():
    original = inspect.getsource(module.oracle.main)
    changed = module.render_main(original)
    for before,after in reversed(module.SEAMS): changed = changed.replace(after,before,1)
    assert changed == original
    assert module.oracle.PREDECLARED_POLICY['relative_L2_max'] == dict(Y=.01,gQ=.02,gK=.02,gV=.02)
    with pytest.raises(ValueError): module.render_main('def main(): pass')

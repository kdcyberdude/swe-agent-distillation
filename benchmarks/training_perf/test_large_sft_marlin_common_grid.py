from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_marlin_common_grid as candidate


def test_both_forward_shapes_use_owned_output_and_restore_on_failure():
    calls = []
    def original(*args,**kwargs):calls.append('fallback');return 'original'
    marlin = SimpleNamespace(ops=SimpleNamespace(marlin_gemm=original))
    tensor = SimpleNamespace(device='owned_device',dtype='BF16')
    def empty(shape,**kwargs):return SimpleNamespace(shape=shape,**kwargs)
    torch = SimpleNamespace(empty=empty)
    def reference(a,q,s,workspace,output):calls.append(output.shape);return output
    backend = SimpleNamespace(reference=reference)
    arguments = (tensor,None,'prepared_Q',None,'prepared_scales',None,None,None,'workspace',
        SimpleNamespace(id=1125899907892224))
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scope(torch,marlin,backend) as stats:
            for width,inner in [(43008,5376),(5376,21504)]:
                value = marlin.ops.marlin_gemm(*arguments,size_m=1024,size_n=width,size_k=inner,
                    use_fp32_reduce=True,use_atomic_add=False,is_zp_float=False)
                assert value.shape == (1024,width)
            assert marlin.ops.marlin_gemm(*arguments,size_m=468,size_n=43008,size_k=5376) == 'original'
            raise RuntimeError('retained failure')
    assert stats == dict(gate_up_calls=1,down_calls=1,fallback_calls=1,restored=True)
    assert marlin.ops.marlin_gemm is original


def test_source_inverses_keep_grid_and_kernel_math_unchanged():
    changed = candidate.cuda_source()
    assert 'kernel<<<128,256,101376,' in changed
    for before,after in reversed(candidate.CUDA_SEAMS):changed = changed.replace(after,before)
    assert changed == candidate.parent.CUDA
    function = candidate.bind.__wrapped__
    source = 'unchanged native template'
    assert function.__globals__['transform'](source) == source
    assert "MARLIN_NAMESPACE_NAME" in function.__globals__['CUDA']

from benchmarks.training_perf import large_sft_runtime_capacity_lossless as candidate


def test_runtime_capacity_keeps_original_integer_writes_and_overflow_lifecycle():
    source=candidate.source()
    assert 'N:tl.constexpr,CAPACITY,OVERFLOW' in source
    assert 'ordinal[:,None]<CAPACITY' in source and 'tl.atomic_or(OVERFLOW,1' in source
    assert candidate.Group.encode.__code__ is candidate.parent.Group.encode.__code__
    assert candidate.Group.encode.__globals__['kernels'] is candidate.kernels
    assert candidate.Group.check is candidate.parent.Group.check and candidate.decode is candidate.parent.decode


def test_actual_triton_signature_disables_value_and_alignment_specialization_without_CUDA():
    import torch
    initialized=torch.cuda.is_initialized()
    kernel=candidate.kernels().pack
    assert kernel.arg_names[5:]==['N','CAPACITY','OVERFLOW'] and kernel.constexprs==[5]
    assert kernel.params[6].do_not_specialize and kernel.params[6].do_not_specialize_on_alignment
    assert torch.cuda.is_initialized()==initialized

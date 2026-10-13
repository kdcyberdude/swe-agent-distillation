"""CPU source seam and flattened kernel contract; no CUDA accuracy claim."""
import pytest
from benchmarks.training_perf import large_sft_batched_fused_attention as sibling


def test_exact_single_seam_inverse():
    changed = sibling.source()
    assert changed.count(sibling.AFTER) == 1
    assert changed.replace(sibling.AFTER, sibling.BEFORE, 1) == sibling.BASE.read_text()


@pytest.mark.parametrize("batch,groups,length,keys,zero", [(4, 2, 7, 11, True), (2, 8, 3, 13, False)])
def test_kernel_flattening_views_strides_and_rounding_flags(batch, groups, length, keys, zero):
    torch = pytest.importorskip("torch")
    p = torch.zeros(batch, groups, length, keys)
    dp = torch.zeros_like(p)
    delta = torch.zeros(batch, groups, length, 1)
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def call(*args, **kwargs):
                calls.append((grid, args, kwargs))
                args[3].zero_()
                args[4].zero_()
            return call
    ledger = dict(backward_pack_calls=0, backward_packed_elements=0)
    counter = dict(launches=0, elements=0)
    high, low = sibling._pack(torch, Kernel(), p, dp, delta, zero, ledger, counter)
    grid, args, kwargs = calls[0]
    assert args[0].shape == (batch * groups, length, keys)
    assert args[0].data_ptr() == p.data_ptr()
    assert args[1].data_ptr() == dp.data_ptr()
    assert args[2].shape == (batch * groups, length, 1)
    assert args[2].data_ptr() == delta.data_ptr()
    assert args[8:11] == p.view(batch * groups, length, keys).stride()
    assert args[14:16] == delta.view(batch * groups, length, 1).stride()[:2]
    assert args[-1] is zero
    assert grid == ((p.numel() + 255) // 256,)
    assert kwargs == dict(BLOCK=256, num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False)
    assert high.shape == low.shape == p.shape
    assert high.dtype == low.dtype == torch.bfloat16
    assert ledger == dict(backward_pack_calls=1, backward_packed_elements=p.numel())
    assert counter == dict(launches=1, elements=p.numel())


def test_scoped_fill_still_restores_on_error():
    from types import SimpleNamespace, ModuleType
    namespace = ModuleType("batched_fused_cpu_source")
    exec(compile(sibling.source(), str(sibling.BASE), "exec"), namespace.__dict__)
    setting = SimpleNamespace(fill_uninitialized_memory=True)
    fake = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    with pytest.raises(RuntimeError, match="intentional"):
        with namespace._empty_fill(fake, lambda: [True, False, False, False, False]):
            assert setting.fill_uninitialized_memory is False
            raise RuntimeError("intentional")
    assert setting.fill_uninitialized_memory is True


def test_explicit_admission():
    with pytest.raises(ValueError, match="admission"):
        sibling.create(None)


def test_training_binding_lengths():
    from benchmarks.training_perf import large_sft_batched_attention as base
    assert sibling.LENGTHS == base.LENGTHS == (32078, 32101, 32140, 32142, 32157, 32212, 32768)

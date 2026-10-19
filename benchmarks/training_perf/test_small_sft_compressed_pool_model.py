"""Lazy CUDA setup, failure restoration and exact selected worker composition."""
from pathlib import Path

import pytest
import torch

import small_sft_compressed_pool_model as candidate
import small_sft_compressed_pool_model_run as worker
import small_sft_compressed_mlp_scratch_model_run as original_worker


@pytest.mark.parametrize('fail', [False, True])
def test_lazy_binding_restores_backward_without_CUDA_on_scope_exit(tmp_path, fail):
    original = torch.autograd.backward
    assert not torch.cuda.is_initialized()
    try:
        with candidate.binding(torch, output=tmp_path, library_path=tmp_path/'absent.so') as state:
            assert torch.autograd.backward is not original
            assert not torch.cuda.is_initialized()
            if fail:
                raise ValueError('expected scope failure')
    except ValueError as error:
        assert fail and str(error)=='expected scope failure'
    assert torch.autograd.backward is original and not torch.cuda.is_initialized()
    assert state['hooks_restored'] and state['CLI_only'] and not state['calls']


def test_worker_composition_preserves_current_recipe_and_original_guard():
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    before = original_worker.rewrite(source)
    changed = worker.rewrite(source)
    assert "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert 'with unbind.binding' in changed and 'compressed.binding' in changed
    assert changed.replace('    import small_sft_compressed_pool_model as backward_pool\n', '').replace(
        'backward_pool.binding(torch, output=output, library_path=_backward_pool_library) as pool_state, ', '')==before
    compile(changed, 'compressed_pool_model_recipe', 'exec')
    with pytest.raises(ValueError):
        worker.rewrite(source.replace('    import small_sft_norm_rope as norm_rope\n', ''))

"""The existing observed warmup stays native; measured callback errors still stop Adam."""
from pathlib import Path
import sys

import pytest
import torch

import small_sft_native_add_model_warm as candidate
import small_sft_native_add_model_warm_run as worker
import small_sft_native_add_model_run as original_worker
from test_small_sft_native_add_model import install_fake_cuda

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu_setup.flops import MatrixArithmetic


def mode():
    result = MatrixArithmetic(device_type='cpu')
    result.phase = 'backward'
    return result


def test_exact_recipe_change_only_warmup_allocation_policy():
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace('import small_sft_native_add_model_warm as native_add',
        'import small_sft_native_add_model as native_add')==original_worker.rewrite(source)
    compile(changed,'native_warmup_recipe','exec')


@pytest.mark.parametrize('bad_counter',[False,True])
def test_native_observed_warmup_then_measured_guard(monkeypatch,tmp_path,bad_counter):
    original,marker,options = install_fake_cuda(monkeypatch,tmp_path,bad_counter=bad_counter)
    native = candidate.parent.selector.library(options['library_path'])
    enabled = [False]
    enable = native.native_add_pool_enable
    def measured_enable(*args):
        enabled[0] = True
        return enable(*args)
    native.native_add_pool_enable = measured_enable
    monkeypatch.setattr(candidate.parent.backend,'stats',lambda handle:dict(live_bytes=0,peak_bytes=0,
        live_allocations=0,verified_allocations=int(enabled[0]),cleanup_errors=0,rejected_allocations=0,last_CUDA_status=0))
    stepped = False
    try:
        with candidate.binding(torch,**options) as state:
            with mode():
                assert torch.autograd.backward('input',retain_graph=True) is marker
            assert state['native_warmup']['completed'] and not state['calls'] and not enabled[0]
            assert torch.autograd.backward('input',retain_graph=True) is marker
            stepped = True
    except RuntimeError as error:
        assert bad_counter and 'before optimizer' in str(error)
    assert stepped is not bad_counter and state['hooks_restored'] and torch.autograd.backward is original
    assert len(state['calls'])==1 and state['calls'][0]['passed'] is not bad_counter
    assert not torch.cuda.is_initialized()


def test_missing_native_observer_rejected_without_loading_library(tmp_path):
    original = torch.autograd.backward
    with pytest.raises(RuntimeError,match='Expected original warmup'):
        with candidate.binding(torch,output=tmp_path,library_path=tmp_path/'absent.so',
                compressed_library_path=tmp_path/'absent2.so'):
            torch.autograd.backward('input')
    assert torch.autograd.backward is original and not torch.cuda.is_initialized()


def test_observer_cannot_remain_active_for_measured_backward(monkeypatch,tmp_path):
    original,marker,options = install_fake_cuda(monkeypatch,tmp_path)
    with pytest.raises(RuntimeError,match='uninstrumented backward'):
        with candidate.binding(torch,**options) as state:
            with mode():
                torch.autograd.backward('input',retain_graph=True)
                torch.autograd.backward('input',retain_graph=True)
    assert not state['calls'] and state['native_warmup']['completed']
    assert torch.autograd.backward is original and not torch.cuda.is_initialized()

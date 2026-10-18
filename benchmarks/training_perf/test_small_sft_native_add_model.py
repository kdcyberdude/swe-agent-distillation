"""Restoration, pre-optimizer rejection and first-error preservation without CUDA."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft_native_add_model as candidate
import small_sft_native_add_model_run as worker
import small_sft_compressed_mlp_scratch_model_run as parent


@pytest.mark.parametrize('fail',[False,True])
def test_lazy_scope_restores_backward_without_loading_CUDA(tmp_path,fail):
    original = torch.autograd.backward
    assert not torch.cuda.is_initialized()
    try:
        with candidate.binding(torch,output=tmp_path,library_path=tmp_path/'absent.so',
                compressed_library_path=tmp_path/'absent-backend.so') as state:
            assert torch.autograd.backward is not original and not torch.cuda.is_initialized()
            if fail: raise ValueError('scope failure')
    except ValueError as error:
        assert fail and str(error)=='scope failure'
    assert torch.autograd.backward is original and not torch.cuda.is_initialized()
    assert state['hooks_restored'] and state['CLI_only'] and not state['calls']


def test_worker_preserves_exact_qualified_recipe():
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace('    import small_sft_native_add_model as native_add\n','').replace(
        'native_add.binding(torch, output=output, library_path=_native_add_library, compressed_library_path=_compressed_pool_library) as add_state, ','')==parent.rewrite(source)
    compile(changed,'native_add_model_recipe','exec')
    with pytest.raises(ValueError):worker.rewrite(source.replace('    import small_sft_norm_rope as norm_rope\n',''))


def install_fake_cuda(monkeypatch,tmp_path,*,bad_counter=False,primary_failure=False):
    progressed, enabled = [False], [False]
    marker = object()
    def original(*args,**kwargs):
        assert args==('input',) and kwargs=={'retain_graph':True}
        progressed[0] = True
        if primary_failure: raise ValueError('first local backward failure')
        return marker
    monkeypatch.setattr(torch.autograd,'backward',original)
    monkeypatch.setenv('LOCAL_RANK','0')
    def memory():
        return {k:0 for k in ['reserved_bytes.all.current','reserved_bytes.all.peak',
            'allocated_bytes.all.current','num_alloc_retries','num_ooms']}
    def snapshot(**kwargs):
        if progressed[0] and primary_failure:raise RuntimeError('secondary inventory failure')
        return []
    monkeypatch.setattr(torch.cuda,'memory_stats',memory)
    monkeypatch.setattr(torch.cuda,'memory_snapshot',snapshot)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:0)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda.memory,'CUDAPluggableAllocator',
        lambda *args:SimpleNamespace(allocator=lambda:None))
    monkeypatch.setattr(torch.cuda,'MemPool',lambda *args,**kwargs:
        SimpleNamespace(id=(0,1),snapshot=lambda **kwargs:[]))
    def enable(*args):
        assert args==(candidate.TOKENS[0]*1536,0,0,1)
        enabled[0] = True
        return 0
    native = SimpleNamespace(native_add_pool_enable=enable,native_add_observer_disable=lambda:0)
    monkeypatch.setattr(candidate.selector,'library',lambda path:native)
    monkeypatch.setattr(candidate.selector,'stats',lambda handle:
        [8,1,1,1,1,0,1,int(bad_counter)] if enabled[0] else [0]*8)
    monkeypatch.setattr(candidate.backend,'library',lambda path:object())
    monkeypatch.setattr(candidate.backend,'stats',lambda handle:dict(live_bytes=0,peak_bytes=0,
        live_allocations=0,verified_allocations=int(progressed[0]),cleanup_errors=0,
        rejected_allocations=0,last_CUDA_status=0))
    library,compressed = tmp_path/'selector.so',tmp_path/'compressed.so'
    library.write_bytes(b'selector');compressed.write_bytes(b'compressed')
    return original,marker,dict(output=tmp_path,library_path=library,compressed_library_path=compressed)


@pytest.mark.parametrize('bad_counter',[False,True])
def test_callback_error_prevents_caller_optimizer(monkeypatch,tmp_path,bad_counter):
    original,marker,options = install_fake_cuda(monkeypatch,tmp_path,bad_counter=bad_counter)
    stepped = False
    try:
        with candidate.binding(torch,**options) as state:
            assert torch.autograd.backward('input',retain_graph=True) is marker
            stepped = True
    except RuntimeError as error:
        assert bad_counter and 'before optimizer' in str(error)
    assert stepped is not bad_counter and torch.autograd.backward is original
    assert state['hooks_restored'] and state['calls'][0]['passed'] is not bad_counter
    assert not torch.cuda.is_initialized()


def test_first_local_failure_survives_inventory_failure(monkeypatch,tmp_path):
    original,marker,options = install_fake_cuda(monkeypatch,tmp_path,primary_failure=True)
    with pytest.raises(ValueError,match='first local backward failure'):
        with candidate.binding(torch,**options) as state:
            torch.autograd.backward('input',retain_graph=True)
    row = state['calls'][0]
    assert 'first local backward failure' in row['primary_error']
    assert 'secondary inventory failure' in row['inventory_error']
    assert state['hooks_restored'] and not state['passed'] and torch.autograd.backward is original
    assert not torch.cuda.is_initialized()

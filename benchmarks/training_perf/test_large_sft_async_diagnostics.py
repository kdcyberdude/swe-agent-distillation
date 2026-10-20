import hashlib
import json
from queue import Queue
from threading import Thread,get_ident
from types import SimpleNamespace
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from benchmarks.training_perf import large_sft_async_diagnostics as module


def test_flat_snapshot_sha_matches_original_ordered_220_parameter_byte_hash():
    parameters=[torch.arange(64,dtype=torch.bfloat16).reshape(32,2)+index%3 for index in range(220)]
    parameters[0]=parameters[0].T
    original=hashlib.sha256()
    for parameter in parameters:original.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    flat=torch.cat([value.contiguous().view(torch.uint8).reshape(-1) for value in parameters])
    assert module.byte_sha(flat)==original.hexdigest()
    flat[-1]^=1
    assert module.byte_sha(flat)!=original.hexdigest()


def test_owned_file_preserves_bf16_words_shape_entries_and_original_scope(tmp_path):
    value=torch.arange(48,dtype=torch.bfloat16).reshape(6,8);path=tmp_path/'owned.safetensors'
    entries=[dict(owner=4,elements=8,offset=0,name='actual-shape-fixture')]
    digest=module.save_owned(value.view(torch.uint8).reshape(-1),value.shape,path,entries,torch)
    assert torch.equal(load_file(str(path))['owned_document_gradients'].view(torch.uint8),value.view(torch.uint8))
    with safe_open(str(path),framework='pt',device='cpu') as reader:
        assert json.loads(reader.metadata()['entries'])==entries
        assert reader.metadata()['scope']=='BF16 owned per-document sums before original native AVG'
    assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AssertionError):module.save_owned(value.view(torch.uint8).reshape(-1),value.shape,path,entries,torch)


def test_parameter_layout_contract_rejects_missing_dtype_or_device_before_copy():
    def parameter(index):return SimpleNamespace(dtype=torch.bfloat16,ndim=2,device=SimpleNamespace(type='cuda',index=4),
        data_ptr=lambda:1000+index,shape=(32,2),stride=lambda:(2,1),numel=lambda:64,element_size=lambda:2)
    parameters=[parameter(index) for index in range(220)]
    assert len(module.parameter_metadata(parameters,torch,4))==220
    with pytest.raises(AssertionError):module.parameter_metadata(parameters[:-1],torch,4)
    parameters[0].dtype=torch.float32
    with pytest.raises(AssertionError):module.parameter_metadata(parameters,torch,4)
    parameters[0].dtype=torch.bfloat16;parameters[0].device.index=5
    with pytest.raises(AssertionError):module.parameter_metadata(parameters,torch,4)


def cpu_worker(tmp_path,*,no_change=False):
    worker=object.__new__(module.Diagnostics);worker.rank=4;worker.owner=get_ident();worker.stream='stream'
    worker.torch=SimpleNamespace(bfloat16=torch.bfloat16,device=lambda *_:'device',cuda=SimpleNamespace(
        current_device=lambda:4,current_stream=lambda _:'stream',set_device=lambda _:None))
    worker.available=Queue(maxsize=2);worker.available.put(1);worker.pending=Queue(maxsize=2);worker.completed=Queue()
    worker.records=[];worker.active=None;worker.submitted=1;worker.error=None;worker.closed=False
    before=torch.arange(32,dtype=torch.uint8);after=before.clone() if no_change else before+1
    owned=torch.arange(48,dtype=torch.bfloat16).reshape(6,8)
    worker.parameter_bytes=before.numel();worker.owned_bytes=owned.numel()*2;worker.owned_shape=owned.shape
    worker.slots=[dict(before=before,after=after,owned=owned.view(torch.uint8).reshape(-1),state='PENDING',generation=1),dict(state='FREE')]
    state=dict(queries=0,ready=False)
    def query():
        state['queries']+=1;state['ready']=state['queries']>=3;return state['ready']
    worker.pending.put(dict(token=(0,1,0),event=SimpleNamespace(query=query),path=str(tmp_path/'owned.safetensors'),entries=[],event_recorded_monotonic_seconds=0.))
    worker.thread=Thread(target=worker.work,daemon=True)
    return worker,state


def test_background_reads_only_after_event_and_closure_returns_every_slot(tmp_path,monkeypatch):
    worker,state=cpu_worker(tmp_path);original=module.byte_sha;reads=[]
    def checked(value):
        assert state['ready'];reads.append(state['queries']);return original(value)
    monkeypatch.setattr(module,'byte_sha',checked);worker.thread.start();report=worker.finish()
    assert reads==[3,3] and report['worker_thread_closed'] and report['all_buffers_returned']
    assert report['all_hash_change_checks_and_gradient_files_complete'] and len(report['records'])==1
    assert not report['actual_GPU_execution_verified'] and not report['model_overhead_qualified']
    assert 'finite_adapters_and_Adam_moments' not in report['records'][0]['adapter_byte_evidence']
    assert report['records'][0]['host_access_after_successful_event_query']


def test_noop_failure_propagates_and_cannot_claim_diagnostic_closure(tmp_path):
    worker,_=cpu_worker(tmp_path,no_change=True);worker.thread.start()
    with pytest.raises(RuntimeError,match='diagnostics failed'):worker.finish()
    worker.thread.join(timeout=1)
    assert not worker.thread.is_alive() and isinstance(worker.error,AssertionError)
    assert not worker.records and worker.slots[0]['state']=='PENDING'

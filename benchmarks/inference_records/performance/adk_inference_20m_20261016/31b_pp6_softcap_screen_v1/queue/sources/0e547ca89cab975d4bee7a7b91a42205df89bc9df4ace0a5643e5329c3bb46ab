from types import SimpleNamespace

import pytest
import torch

import inference_mirage_softcap_pp6_worker as worker


def config():
    return (SimpleNamespace(dtype=torch.bfloat16,quantization='compressed-tensors',max_model_len=32768,
        hf_text_config=SimpleNamespace(hidden_size=5376,num_hidden_layers=60,vocab_size=262144,final_logit_softcapping=30.)),
        SimpleNamespace(tensor_parallel_size=1,pipeline_parallel_size=6,data_parallel_size=1),
        SimpleNamespace(cache_dtype='auto',kv_sharing_fast_prefill=False))


def test_original_model_precision_topology_and_context_are_binding():
    worker.validate(*config(),None)
    for field,value,position in [('dtype',torch.float16,0),('max_model_len',65536,0),('tensor_parallel_size',2,1),
                                 ('pipeline_parallel_size',3,1),('data_parallel_size',2,1),('cache_dtype','fp8',2),
                                 ('kv_sharing_fast_prefill',True,2)]:
        c=config();setattr(c[position],field,value)
        with pytest.raises(ValueError,match='original32K'):worker.validate(*c,None)
    with pytest.raises(ValueError,match='original32K'):worker.validate(*config(),object())


def test_disabled_path_is_actual_native_and_selector_preserves_arguments():
    owner=SimpleNamespace(mirage_softcap_enabled=False);calls=[]
    def native(*a,**kw):calls.append(('native',a,kw));return 'native result'
    def optimized(*a,**kw):calls.append(('mirage',a,kw));return 'mirage result'
    route=worker.routed(owner,native,optimized);head=object();x=object()
    assert route(None,head,x,skip_gather=True)=='native result'
    owner.mirage_softcap_enabled=True
    assert route(None,head,x,skip_gather=False)=='mirage result'
    assert calls==[('native',(head,x),dict(skip_gather=True)),('mirage',(head,x),dict(skip_gather=False))]


def test_selector_rejects_nonboolean_and_reports_real_counter_api(monkeypatch):
    w=object.__new__(worker.PP6SoftcapMirageWorker);w.mirage_uuid='example';w.parallel_config=SimpleNamespace(rank=5)
    w.mirage_states=[object()];w.mirage_kernel=SimpleNamespace(hits=lambda device:17)
    monkeypatch.setattr(worker.torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(worker.torch.cuda,'current_device',lambda:0)
    with pytest.raises(ValueError,match='boolean'):w.mirage_softcap_set(1)
    result=w.mirage_softcap_set(True)
    assert result['enabled'] and result['hits']==17 and result['eligible_layers']==1
    assert result['worker_class']=='PP6SoftcapMirageWorker'

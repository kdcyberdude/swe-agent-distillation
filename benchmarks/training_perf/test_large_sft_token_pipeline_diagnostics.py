from copy import deepcopy
import hashlib
import os
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as candidate


def namespace(tmp_path):
    first=torch.nn.Parameter(torch.arange(4,dtype=torch.bfloat16).view(2,2))
    second=torch.nn.Parameter(torch.ones((1,2),dtype=torch.bfloat16))
    first.grad=torch.full_like(first,.125);second.grad=torch.zeros_like(second)
    bits=torch.arange(24,dtype=torch.int16).view(6,4);bits[0,0]=-32768;bits[0,1]=32767
    send=bits.view(torch.bfloat16)
    report={};published=[]
    return dict(report=report,rank=0,repetition=2,norm=3.,reference=2.,
        plan=dict(first_gradient_reference=2.25,source_sha256={'worker':'sha'}),indices=[0],
        documents=[dict(document=i) for i in range(6)],losses=[.1]*6,output=tmp_path,
        selected=[('first',first,0),('second',second,1)],
        optimizer=SimpleNamespace(state={first:dict(exp_avg=torch.ones_like(first),
            exp_avg_sq=torch.full_like(first,2),step=torch.tensor(1.))}),
        description=dict(entries=[dict(name='first',owner=0,offset=0,elements=4,shape=(2,2)),
            dict(name='second',owner=1,offset=0,elements=2,shape=(1,2))]),
        send=send,initial_digest='initial',publish=lambda:published.append(deepcopy(report)),published=published)


def test_failed_gate_retains_actual_preclip_state_and_all_document_gradient_bits(tmp_path):
    value=namespace(tmp_path);versions=[p._version for _,p,_ in value['selected']];send_version=value['send']._version
    candidate.retain_failed_gate(value)
    report=value['report'];evidence=report['failed_gradient_evidence']
    assert report['failed_gradient_gate']['actual_norm']==3. and report['failed_gradient_gate']['relative_error']==.5
    assert report['failed_gradient_gate']['prospective_limit']==.05 and evidence['complete']
    directory=tmp_path/'rank0.update2.failed_norm'
    first=load_file(str(directory/'parameter000.safetensors'));second=load_file(str(directory/'parameter001.safetensors'))
    for document in range(6):
        assert torch.equal(first[f'document{document}_gradient_before_route_AVG'].view(torch.int16),
            value['send'][document].view(2,2).view(torch.int16))
    assert torch.equal(first['gradient_after_original_AVG'],value['selected'][0][1].grad)
    assert first['Adam_step'].item()==1 and 'Adam_exp_avg_sq' in first
    assert not any(name.startswith('document') for name in second)
    assert evidence['metadata_sha256']==candidate.base.sha(directory/'metadata.json')
    assert candidate.base.read(directory/'metadata.json')['documents']==value['documents']
    assert [p._version for _,p,_ in value['selected']]==versions and value['send']._version==send_version
    assert value['published'][0]['failed_gradient_gate']['completed_documents']==6


def test_capture_error_keeps_actual_failed_norm_and_does_not_modify_gradients(tmp_path,monkeypatch):
    import safetensors.torch
    def fail(*_args,**_kwargs):raise OSError('bounded capture failure')
    monkeypatch.setattr(safetensors.torch,'save_file',fail)
    value=namespace(tmp_path);gradient=value['selected'][0][1].grad.clone()
    candidate.retain_failed_gate(value)
    assert value['report']['failed_gradient_gate']['actual_norm']==3.
    assert value['report']['failed_gradient_evidence']['complete'] is False
    assert 'bounded capture failure' in value['report']['failed_gradient_evidence']['capture_error']
    assert torch.equal(value['selected'][0][1].grad,gradient)


def test_worker_inverse_keeps_both_prospective_gates_and_reports_closed_native_owners():
    source=candidate.source();compile(source,'diagnostic worker','exec')
    assert "assert abs(norm-reference)/reference<=.05,'Unchanged prospective gradient trajectory gate'" in source
    assert "assert repetition or abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference']<=.05" in source
    assert source.index('_retain_failed_gate(locals())')<source.index("'Unchanged prospective gradient trajectory gate'")
    assert "assert weight_cache.closed and not weight_cache.values and weight_cache.bytes==0" in source
    assert 'assert not owner.active and owner.raw_bytes==0 and not owner.raw_items' in source


@pytest.mark.parametrize('change',['none','size','header_same_stat','identity'])
def test_checkpoint_guard_matches_original_stat_and_header_contract(tmp_path,change):
    path=tmp_path/'model.safetensors';header=b'{"original":"metadata"}'
    path.write_bytes(struct.pack('<Q',len(header))+header+b'weights')
    stat=path.stat();record=dict(path=str(path),bytes=stat.st_size,
        stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],header_sha256=hashlib.sha256(header).hexdigest())
    if change=='size':path.write_bytes(path.read_bytes()+b'x')
    elif change=='header_same_stat':
        data=bytearray(path.read_bytes());data[10]^=1;path.write_bytes(data)
        os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    elif change=='identity':record['stat'][1]+=1
    if change=='none':
        assert candidate.verify_checkpoint(record)['header_sha256']==record['header_sha256']
    else:
        with pytest.raises(AssertionError,match='Checkpoint'):candidate.verify_checkpoint(record)

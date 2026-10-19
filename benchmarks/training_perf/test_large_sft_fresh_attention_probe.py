from copy import deepcopy
import math

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_fresh_attention_probe as probe

metadata=probe.metadata


def manifest():
    total=32212;shapes=dict(Q=[1,32,total,512],K=[1,4,total,512],V=[1,4,total,512],gO=[1,total,32,512])
    blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
    return dict(schema='large_sft_fresh_global47_attention_capture_v1',
        lineage=dict(seed=7,repetition=0,document=2,layer=47,physical_gpu=4),
        positions=metadata.oracle.positions(total),query_heads=[*range(8),*range(24,32)],kv_heads=[0,3],
        original_FP64_policy=deepcopy(metadata.oracle.PREDECLARED_POLICY),additional_FP64_KV_groups=[3],window=None,scale=1.,dropout=0.,
        all_forward_replay_Q_words_exact=True,canonical_CPU_storage=True,original_packet_strides_retained=True,
        all_retained_operands_and_samples_finite=True,incoming_nonzero=True,native_frame_methods_restored=True,reset_warmup_only=True,
        measured_update_capture=False,frozen_weights_exported=False,arithmetic_qualified=False,MFU_qualified=False,
        tensors={name:dict(shape=shape,stride=[math.prod(shape[i+1:]) for i in range(4)],dtype='torch.bfloat16',logical_bytes=2*math.prod(shape)) for name,shape in shapes.items()},
        source_packet_strides=[dict(phase=phase,start=start,end=end,source_strides={name:[512,512,512,1] for name in (('Q','K','V') if phase=='F' else ('Q','gO'))})
            for phase,ranges in (('F',blocks),('B',reversed(blocks))) for start,end in ranges])


def test_manifest_requires_fixed_policy_full_packet_order_and_original_positions():
    report=manifest();assert metadata.validate_manifest(report)==(None,32212,4)
    for change in ('policy','packet','heads','restoration'):
        bad=deepcopy(report)
        if change=='policy':bad['original_FP64_policy']['relative_L2_max']['gK']=.03
        if change=='packet':bad['source_packet_strides'][-1]['end']=1023
        if change=='heads':bad['query_heads'][-1]=23
        if change=='restoration':bad['native_frame_methods_restored']=False
        with pytest.raises(AssertionError):metadata.validate_manifest(bad)


def test_actual_safetensor_header_rejects_wrong_shapes_dtype_and_extra_tensors(tmp_path):
    path=tmp_path/'sample.safetensors';save_file(dict(gQ=torch.ones((2,3,4),dtype=torch.bfloat16)),str(path))
    metadata.tensor_headers(path,dict(gQ=[2,3,4]))
    with pytest.raises(AssertionError):metadata.tensor_headers(path,dict(gQ=[2,3,5]))
    save_file(dict(gQ=torch.ones((2,3,4),dtype=torch.float32)),str(path))
    with pytest.raises(AssertionError):metadata.tensor_headers(path,dict(gQ=[2,3,4]))
    save_file(dict(gQ=torch.ones((2,3,4),dtype=torch.bfloat16),extra=torch.ones(1)),str(path))
    with pytest.raises(AssertionError):metadata.tensor_headers(path,dict(gQ=[2,3,4]))


def test_original_word_zero_FP64_outlier_gates_and_bounds_stay_in_place():
    changed=probe.source()
    for before,after in reversed(probe.SEAMS):changed=changed.replace(after,before,1)
    assert changed==probe.parent.parent.source()
    source=probe.metadata.producer.__file__
    plan=dict(mode='operation_only',updates=0,layer=47,physical_gpu=2,worker_seconds=240,
        GPU_cap_bytes=12*2**30,host_cap_bytes=12*2**30,original_FP64_policy=deepcopy(metadata.oracle.PREDECLARED_POLICY),
        additional_FP64_KV_groups=[3],zero_incoming=True,source_sha256={},
        capture_source=dict(path=source,sha256=metadata.sha(source)))
    assert probe.validate_plan(plan) is plan
    with pytest.raises(ValueError):probe.validate_plan({**plan,'zero_incoming':False})
    with pytest.raises(ValueError):probe.validate_plan({**plan,'GPU_cap_bytes':13*2**30})


def test_actual_model_derivative_groups_use_correct_query_and_KV_samples(tmp_path,monkeypatch):
    path=tmp_path/'actual.safetensors'
    values={name:torch.arange(heads*3*4).reshape(heads,3,4).to(torch.bfloat16) for name,heads in (('Y',16),('gQ',16),('gK',2),('gV',2))}
    save_file(values,str(path));monkeypatch.setattr(torch.Tensor,'cuda',lambda value:value)
    def errors(torch,actual,expected,name):return dict(passed=torch.equal(actual.view(torch.int16),expected.view(torch.int16)))
    monkeypatch.setattr(metadata.oracle,'operation_errors',errors)
    for head,group in ((0,0),(3,1)):
        reference={name:value[group*(8 if name in ('Y','gQ') else 1):(group+1)*(8 if name in ('Y','gQ') else 1)] for name,value in values.items()}
        retained=dict(Y={'untouched':True})
        result=probe.actual_errors(torch,dict(actual_model_samples=dict(path=str(path))),head,reference,retained)
        assert result['Y'] is retained['Y']
        assert all(result['actual_model_'+name]['passed'] for name in values)


def test_capture_identity_is_checked_once_inside_original_operation_loader(monkeypatch):
    expected=dict(path='producer.py',sha256='approved')
    loaded=(dict(lineage=dict(capture_source=expected)),(None,32212,4),{},dict(initial_adapter_sha256='initial'))
    calls=[]
    def load(job,layer):calls.append((job,layer));return loaded
    monkeypatch.setattr(metadata,'load_capture',load)
    def run(plan,output):return capture.load_diagnostic_metadata('closed_job',47)
    monkeypatch.setattr(probe,'run_bound',run)
    assert probe.run(dict(capture_source=expected),None) is loaded and calls==[('closed_job',47)]
    with pytest.raises(AssertionError):probe.run(dict(capture_source={**expected,'sha256':'different'}),None)

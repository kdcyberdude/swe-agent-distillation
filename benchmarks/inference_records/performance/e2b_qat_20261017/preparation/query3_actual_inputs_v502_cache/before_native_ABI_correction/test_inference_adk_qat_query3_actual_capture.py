"""Check capture selection and forwarding without importing CUDA or changing data."""
from pathlib import Path
from enum import IntEnum

import pytest
import inference_adk_qat_query3_actual_capture as capture


def arguments(contexts=120,maximum=3,window=(-1,-1)):
    return dict(seqused_k=[1]*contexts,max_seqlen_q=maximum,window_size=window,q=object())


def test_exact_forwarding_and_only_first_target(monkeypatch):
    calls=[];saved=[];sentinel=object()
    def candidate(**kwargs):calls.append(kwargs);return sentinel
    native=object()
    monkeypatch.setenv('VLLM_Q3_ACTUAL_CAPTURE','/work/results/attention_capture')
    monkeypatch.setattr(capture,'record',lambda *args:saved.append(args))
    forward=capture.wrap(candidate,native)
    for values in (arguments(119),arguments(maximum=2),arguments(window=(511,0)),arguments(),arguments()):
        assert forward(**values) is sentinel
        assert calls[-1]['q'] is values['q']
    assert len(calls)==5 and len(saved)==1
    assert saved[0][1] is native and saved[0][2] is candidate
    assert saved[0][3]==Path('/work/results/attention_capture')


def test_first_capture_failure_propagates(monkeypatch):
    saved=[]
    def rejected(*args):saved.append(args);raise RuntimeError('capture failed')
    monkeypatch.setenv('VLLM_Q3_ACTUAL_CAPTURE','/work/results/capture')
    monkeypatch.setattr(capture,'record',rejected)
    forward=capture.wrap(lambda **kwargs:None,object())
    with pytest.raises(RuntimeError,match='capture failed'):forward(**arguments())
    assert len(saved)==1


def test_scalar_metadata_is_explicit():
    assert capture.scalar((1,False,None,'auto',.5))==[1,False,None,'auto',.5]
    with pytest.raises(ValueError):capture.scalar(object())


def test_native_quantization_enum_keeps_type_and_value():
    class Quantization(IntEnum):
        NONE=0
    result=capture.scalar(Quantization.NONE)
    assert result['name']=='NONE' and result['value']==0
    assert result['enum_type'].endswith('.Quantization')

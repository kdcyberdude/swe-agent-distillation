from pathlib import Path
from types import CodeType,FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_checkpoint_scalar_probe as candidate
from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics


@pytest.mark.parametrize('kind',['local','global','stage'])
def test_actual_composed_probe_keeps_canonical_loader_and_verifier_namespace(monkeypatch,kind):
    compiled=[];verified=[];writes=[];checkpoints=[]
    original_compile=candidate.canonical.probe_compile
    def capture(source,filename,mode):
        actual=original_compile(source,filename,mode)
        run=next(value for value in actual.co_consts if isinstance(value,CodeType) and value.co_name=='run')
        assert '_verify_checkpoint_scalars' in run.co_names
        assert 'expected_checkpoint_layer_scalar_sha256' in run.co_consts
        keywords=[name for value in run.co_consts if isinstance(value,tuple) for name in value]
        assert 'all_input_gradient_bytes' in keywords and 'all_output_bytes' in keywords
        compiled.append(actual)
        # Execute the actual composed namespace without GPU/model statements.
        return compile('def run(plan,output):\n _namespace_witness(_verify_checkpoint_scalars)\n',filename,mode)
    monkeypatch.setattr(candidate.canonical,'probe_compile',capture)
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda record:checkpoints.append(record))
    result=dict(execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=1 if kind=='local' else 0,
        closed=True,puts=32,takes=32)))
    base=SimpleNamespace(read=lambda _:result,write=lambda path,value:writes.append(value.copy()))
    fake_local=SimpleNamespace(**{**vars(candidate.pipeline.parent.local),'base':base,
        '_namespace_witness':lambda function:verified.append(function)})
    fast=SimpleNamespace(**{**vars(candidate.pipeline.parent),'local':fake_local})
    pipeline=SimpleNamespace(**{**vars(candidate.pipeline),'parent':fast})
    execute=FunctionType(candidate.run.__code__,{**vars(candidate),'pipeline':pipeline},'run')
    path=candidate.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    execute(dict(checkpoint_identity=dict(path=str(path)),source_sha256={},
        expected_checkpoint_layer_scalar_sha256='actual checkpoint'),Path('/tmp/not-executed'),kind)
    assert len(compiled)==len(checkpoints)==1
    assert verified==[candidate.canonical.verify]
    if kind!='stage':
        assert len(writes)==2 and writes[-1]['production_GPU_MLP_cache']==(kind=='local')

from pathlib import Path
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_cached_probe_v2 as candidate


@pytest.mark.parametrize('kind',['local','global'])
def test_actual_cached_probe_source_reproduces_failure_and_fixed_source_compiles_before_GPU(kind):
    control=dict(passed=True,complete=True,total_tokens=32212,norm_native_reductions=False,
        LoRA_B_operation_override=.001,source_sha256={},
        inputs=dict(path='represented_inputs',sha256='same'),reference=dict(path='native_reference',sha256='same'))
    captured=[];written=[]
    def read(path):return control if str(path)=='control.json' else {}
    fake=SimpleNamespace(run=candidate.parent.local.run,_captured=captured,
        base=SimpleNamespace(read=read,sha=lambda _path:'same',write=lambda path,value:written.append(value)))
    def compiler(source,filename,mode):
        compile(source,filename,mode)
        assert 'publish();assert reference_path.is_file()' in source
        captured.append(source)
        return compile('def run(plan,output):pass',filename,mode)
    overrides=dict(local=fake,compile=compiler)
    plan=dict(native_control_result='control.json',source_sha256={})
    old=FunctionType(candidate.parent.run.__code__,{**candidate.parent.run.__globals__,**overrides},'run')
    with pytest.raises(AssertionError,match='expressions preserved'):
        old(plan,Path('/tmp/not-executed'),kind)
    assert not captured
    fixed=FunctionType(candidate.run.__code__,{**candidate.run.__globals__,**overrides},'run')
    fixed(plan,Path('/tmp/not-executed'),kind)
    assert len(captured)==len(written)==1
    assert written[0]['cached_attention_placeholder'] and written[0]['attention_kind']==kind

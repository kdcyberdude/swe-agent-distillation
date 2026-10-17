import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

from benchmarks.training_perf import large_sft_global_native_pack_layer as layer
from benchmarks.training_perf import large_sft_global_native_pack_layer_probe as probe


def test_native_provider_changes_only_the_operation_tested_forward_body_and_debug_storage():
    source=layer.provider_source()
    inverse=source.replace('_native_pack.source()','current.backward.source()',1).replace(
        'exporter.pack(logits,start,length,False)','exporter.pack(logits,start,length,True)',1)
    assert inverse==inspect.getsource(layer.global_layer.provider)
    assert layer.GlobalLayer.__init__.__globals__['_global_provider'] is layer.provider
    assert layer.GlobalLayer.__init__.__kwdefaults__==dict(GPU_MLP=False)
    assert layer.GlobalLayer.finish is layer.parent.GlobalLayer.finish
    assert layer.LocalLayer is layer.parent.LocalLayer


def test_actual_composed_probe_uses_fixed_control_inverse_and_global_candidate_without_mutation():
    control=dict(passed=True,complete=True,total_tokens=32212,norm_native_reductions=False,
        LoRA_B_operation_override=.001,source_sha256={},
        inputs=dict(path='represented_inputs',sha256='same'),reference=dict(path='native_reference',sha256='same'))
    captured=[];written=[]
    report=dict(execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0,closed=True,puts=32,takes=32)))
    def read(path):return control if str(path)=='control.json' else report
    def compiler(source,filename,mode):
        compile(source,filename,mode)
        assert 'publish();assert reference_path.is_file()' in source
        assert 'policy.text_model.layers[59].named_parameters()' in source
        captured.append(source);return compile('def run(plan,output):pass',filename,mode)
    fake_base=SimpleNamespace(read=read,sha=lambda _: 'same',write=lambda path,value:written.append(value.copy()))
    fake_local=SimpleNamespace(run=probe.cached.parent.local.run,base=fake_base)
    fast_context=SimpleNamespace(**{**vars(probe.parent.parent),'local':fake_local,'compile':compiler})
    pipeline=SimpleNamespace(**{**vars(probe.parent),'parent':fast_context})
    original=probe.parent.parent.run
    execute=FunctionType(probe.run.__code__,{**vars(probe),'parent':pipeline},'run')
    execute(dict(native_control_result='control.json',source_sha256={}),Path('/tmp/not-executed'))
    assert len(captured)==1 and len(written)==3
    assert written[-1]['native_forward_parts_reused'] and written[-1]['production_GPU_MLP_cache'] is False
    assert probe.parent.parent.run is original

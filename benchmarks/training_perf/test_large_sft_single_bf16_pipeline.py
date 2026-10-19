from types import SimpleNamespace

from benchmarks.training_perf import large_sft_single_bf16_pipeline as module


def test_init_and_real_reset_replace_only_globals_and_keep_native_caches(monkeypatch):
    local=SimpleNamespace(index=4,frame=object(),core=object(),values=object())
    global_layer=SimpleNamespace(index=5,total=32212,values=SimpleNamespace(device='device'))
    cache=global_layer.values;local_frame=local.frame;local_core=local.core;calls=[]
    def initialize(self):self.layers=[local,global_layer];self.torch=object()
    def reset(self,total,positions):
        global_layer.total=total;global_layer.frame='native-reset';return 'reset-result'
    def provider(layer,torch,total,device):
        assert layer is global_layer and total==layer.total and device=='device'
        calls.append(total);return object(),SimpleNamespace()
    monkeypatch.setattr(module.parent.Stage,'__init__',initialize)
    monkeypatch.setattr(module.parent.Stage,'reset',reset)
    monkeypatch.setattr(module.attention,'provider',provider)
    stage=module.Stage();first=global_layer.frame
    assert stage.reset(32078,object())=='reset-result'
    assert calls==[32212,32078] and global_layer.frame is not first
    assert global_layer.frame.single_BF16_global_products is True
    assert global_layer.values is cache and local.frame is local_frame and local.core is local_core


def test_actual_worker_keeps_original_objective_update_and_all_observers():
    assert module._worker.__code__ is module.parent._worker.__code__
    assert module._worker.__globals__['layers'].Stage is module.Stage
    for key in ('schedule','_record_trajectory','_record_optimizer','_record_stage_profile','_record_allocator'):
        assert module._worker.__globals__[key] is module.parent._worker.__globals__[key]
    assert module.main.__globals__['rank_main'] is module.rank_main
    assert module.main.__globals__['validate_plan'] is module.validate_plan

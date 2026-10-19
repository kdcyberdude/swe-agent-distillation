from types import SimpleNamespace
import ast
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_down_capture as candidate


def test_capture_only_wraps_the_unchanged_two_card_updates_and_weight_lifetimes():
    parent=candidate.pilot
    assert candidate.Cache.__bases__==(parent.Cache,)
    assert candidate.worker.__code__ is parent.worker.__code__
    for key,value in parent.worker.__globals__.items():
        if key not in ('_resident','_make_execution','_record_stage_profile'):
            assert candidate.worker.__globals__[key] is value
    assert candidate.worker.__globals__['_resident'].binding is candidate.weights
    assert candidate.native_binding.__wrapped__.__code__ is parent.native_binding.__wrapped__.__code__
    assert candidate.weights.__wrapped__.__code__ is parent.weights.__wrapped__.__code__
    assert candidate.bound_rank.__code__ is parent.bound_rank.__code__
    assert len(candidate.STEMS)==7 and all(name.endswith('.mlp.down_proj') for name in candidate.STEMS)


def test_all_seven_actual_warm_inputs_required_and_measured_capture_forbidden(monkeypatch):
    monkeypatch.setitem(candidate.pilot.worker.__globals__,'_record_stage_profile',lambda _:None)
    report={};cache=SimpleNamespace(captured={},capture_open=True)
    scope=dict(report=report,repetition=0,rank=4,weight_cache=cache)
    with pytest.raises(AssertionError):candidate.record_profile(scope)
    cache.captured=dict.fromkeys(candidate.STEMS,{'actual':True});candidate.record_profile(scope)
    assert not cache.capture_open and report['actual_GPU4_down_VJP_inputs']['reset_warmup_only']
    assert not report['actual_GPU4_down_VJP_inputs']['measured_update_capture']
    scope['repetition']=1;candidate.record_profile(scope)
    cache.capture_open=True
    with pytest.raises(AssertionError):candidate.record_profile(scope)


def test_other_ranks_cannot_claim_gpu4_down_captures(monkeypatch):
    monkeypatch.setitem(candidate.pilot.worker.__globals__,'_record_stage_profile',lambda _:None)
    cache=SimpleNamespace(captured={},capture_open=True);scope=dict(report={},repetition=0,rank=0,weight_cache=cache)
    candidate.record_profile(scope)
    assert scope['report']['actual_GPU4_down_VJP_inputs']['cases']==[]
    cache.captured={'foreign':{}};cache.capture_open=True
    with pytest.raises(AssertionError):candidate.record_profile(scope)


def test_capture_admission_rejects_training_recipe_or_bound_changes(monkeypatch):
    previous=dict(mode='pilot',updates=2,operation={'targets':2027},cost={'host':164},schema='old')
    control=dict(passed=True,all_three_actual_updates_finite_and_identical_across_ranks=True)
    references={'plan':previous,'proof':control}
    monkeypatch.setattr(candidate.pilot.parent.parent.parent,'reference',lambda record:references[record])
    monkeypatch.setattr(candidate.pilot,'validate_plan',lambda plan:{**plan,'_checkpoint_identity_verified':True})
    plan=dict(**previous,GPU24_VJP_control_plan='plan',GPU24_VJP_control_readout='proof',capture_actual_GPU4_down_VJP_incomings=True)
    assert candidate.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('updates',3),('operation',{'targets':2028}),('cost',{'host':192})]:
        with pytest.raises(AssertionError):candidate.validate_plan({**plan,key:value})


def test_actual_native_tuple_descriptor_passes_capture_layout_without_changing_matrix_result(tmp_path,monkeypatch):
    source=Path(candidate.base.ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py').read_text()
    node=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='make_native_marlin_spec')
    def require(condition,message):
        assert condition,message
    checkpoint=candidate.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct'
    namespace=dict(Path=Path,BASE=checkpoint,require=require,checkpoint_stat=lambda path:tuple(path.stat()[key] for key in (0,1,6)))
    exec(compile(ast.get_source_segment(source,node),'<actual-native-descriptor>','exec'),namespace)
    stem=sorted(candidate.STEMS)[0];spec=namespace['make_native_marlin_spec'](checkpoint,stem,(5376,21504))
    assert isinstance(spec['shape'],tuple)
    dtype=object();incoming=SimpleNamespace(shape=(1024,5376),dtype=dtype,device=SimpleNamespace(index=4),
        stride=lambda:(5376,1),ne=lambda _:SimpleNamespace(any=lambda:True))
    incoming.detach=lambda:SimpleNamespace(cpu=lambda:SimpleNamespace(contiguous=lambda:incoming))
    torch=SimpleNamespace(bfloat16=dtype,isfinite=lambda _:SimpleNamespace(all=lambda:True))
    cache=object.__new__(candidate.Cache);cache.stats={'rank':4};cache.capture_open=True;cache.captured={}
    expected=object();monkeypatch.setattr(candidate.pilot.Cache,'matmul',lambda *_:expected)
    import safetensors.torch
    monkeypatch.setattr(safetensors.torch,'save_file',lambda _,path:Path(path).write_bytes(b'CPU-layout-test-only'))
    monkeypatch.setitem(candidate.ACTIVE,'report',dict(active_overlap_compute=dict(phase='B',repetition=0,document=0,start=30720,end=31744)))
    monkeypatch.setitem(candidate.ACTIVE,'output',tmp_path)
    assert cache.matmul(torch,incoming,SimpleNamespace(shape=(5376,21504)),spec) is expected
    assert cache.captured[stem]['source_stride']==[5376,1]
    cache.captured.clear()
    with pytest.raises(AssertionError):cache.matmul(torch,incoming,SimpleNamespace(shape=(21504,5376)),spec)

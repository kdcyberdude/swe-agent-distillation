from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf import large_sft_root_anchor_cache as m
from benchmarks.training_perf.large_sft_root_anchor_stage_probe import validate_settings


def test_anchor_layout_and_missing_field_copies_preserve_natural_tail_offsets():
    assert m.host_fields(20,20,True)==(('root',5376),('O',5376))
    assert m.host_fields(20,21,True)==(('O',5376),)
    fields=m.host_fields(20,21,False)
    rows=m.ranges(fields,['gate','up'],397)
    assert rows==[dict(start=5376*397,end=(5376+43008)*397,
        fields=[('gate',5376*397,21504*397),('up',(5376+21504)*397,21504*397)])]
    assert len(m.ranges(m.values.FIELDS,['root','down'],1))==2
    with pytest.raises(AssertionError):m.ranges(fields,['root'],397)


class CPURoots(m.Roots):
    """Exercise dependency/reuse math independently of CUDA transfer methods."""
    def stream_check(self):pass
    def join(self,row):return row['value']
    def field(self,index,start,name):
        assert index in self.live and start==0,'Source record is not live'
        return self.payload[index,name]


def cpu_roots():
    root=torch.ones((1,1,5376),dtype=torch.bfloat16)
    modules={};payload={};expected={};count=[]
    for index in (20,21,22):
        def norm(x):count.append(1);return x
        module=SimpleNamespace(enable_moe_block=False,hidden_size_per_layer_input=0,
            post_attention_layernorm=norm,post_feedforward_layernorm=norm,
            layer_scalar=torch.tensor([.75],dtype=torch.bfloat16))
        modules[index]=module;payload[index,'root']=root
        payload[index,'O']=torch.full_like(root,2**-8);payload[index,'down']=torch.full_like(root,.5)
        expected[index,0]=m.digest(torch,root)
        with torch.no_grad():root=m.epilogue.replay(torch,module,root,payload[index,'O'],payload[index,'down'])
    plan=CPURoots(torch,SimpleNamespace(text_model=SimpleNamespace(layers=modules)),[20,21,22],True)
    plan.live={20,21,22};plan.payload=payload;plan.expected=expected
    plan.caches={i:SimpleNamespace(document=0,check=lambda start:None) for i in modules}
    count.clear()
    return plan,count


def test_replay_cache_reuses_prefix_and_checks_actual_forward_hash():
    roots,count=cpu_roots();value=roots.root(22,0)
    assert m.digest(torch,value)==roots.expected[22,0] and roots.reconstructed==2
    assert len(count)==4 and roots.root(22,0) is value and len(count)==4
    assert roots.checked_count==3
    roots,count=cpu_roots();roots.expected[21,0]='wrongforwardroot'
    with pytest.raises(AssertionError,match='actual forward input'):roots.root(22,0)
    roots,count=cpu_roots();roots.live.remove(20)
    with pytest.raises(AssertionError,match='not live'):roots.root(22,0)


def test_worker_scoped_binding_restores_classes_modules_and_inherited_attributes_on_failure():
    objects=(m.mixed.Stage,m.local,m.cache.Cache,m.local.LocalLayer,m.mixed)
    before=[dict(vars(obj)) for obj in objects]
    with pytest.raises(RuntimeError,match='intentional test failure'):
        with m.binding() as proof:raise RuntimeError('intentional test failure')
    assert proof['restored'] and not m.BOUND and m.BUILD is m.INDEX is None
    for obj,attributes in zip(objects,before):
        assert set(vars(obj))==set(attributes)
        assert all(vars(obj)[name] is value for name,value in attributes.items())


def test_debug_stage_contract_cannot_enable_model_updates_or_drop_hash_control():
    plan=dict(physical_gpu=3,selected_layer_indices=list(range(20,29)),worker_seconds=600,host_bound_GiB=64,
        root_anchor_stride=3,root_hash_debug=True,connections=8,updates=0)
    assert validate_settings(plan) is plan
    for key,value in (('physical_gpu',6),('root_hash_debug',False),('updates',1),('root_anchor_stride',4)):
        with pytest.raises(AssertionError):validate_settings({**plan,key:value})

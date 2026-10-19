"""CPU checks of diagnostic joins, stored strides and selected sample geometry."""
import copy
import pytest
import torch
from benchmarks.training_perf import large_sft_capture_oracle_probe as probe
from benchmarks.training_perf.large_sft_long_oracle_probe import selected_reference


def metadata(layer=59):
    window=1024 if layer==0 else None;dim,kv=(256,16) if window else (512,4)
    shapes={'Q':[1,32,32212,dim],'K':[1,kv,32212,dim],'V':[1,kv,32212,dim],'gO':[1,32212,32,dim]}
    tensors={n:dict(shape=s,stride=[s[1]*s[2]*s[3],s[2]*s[3],s[3],1],dtype='torch.bfloat16',logical_bytes=2*torch.tensor(s).prod().item()) for n,s in shapes.items()}
    source={'file':'digest'};plan=dict(diagnostic_initial_adapter_sha256='a'*64,source_sha256=source,operation={'actual_tokens':[32140,32101,32212,32142,32078,32157]})
    manifest=dict(layer=layer,rank=2,source_sha256=source,window=window,scale=1.,dropout=0.,stage='Immediately before actual candidate core.vjp',tensors=tensors)
    initial=dict(initial_adapter_match=True,initial_adapter_sha256='a'*64,source_sha256=source)
    summary=dict(diagnostic_complete=True,measured_updates=0,warmup_optimizer_updates=1,captured_layers=[0,5,59])
    return manifest,initial,summary,plan


@pytest.mark.parametrize('layer',[0,5,59])
def test_actual_geometry_and_boundaries(layer):
    assert probe.validate_capture_metadata(*metadata(layer),layer)[1]==32212
    assert probe.positions(32212)==[0,1,255,256,511,512,1023,1024,16106,32210,32211]
    assert probe.selected_reference is selected_reference


@pytest.mark.parametrize('failure',['digest','window','shape','stride','completion','source'])
def test_bad_metadata_fails_closed(failure):
    m,i,s,p=metadata()
    if failure=='digest':i['initial_adapter_sha256']='b'*64
    elif failure=='window':m['window']=1024
    elif failure=='shape':m['tensors']['Q']['shape'][1]=8
    elif failure=='stride':m['tensors']['Q']['stride'][-1]=2
    elif failure=='completion':s['measured_updates']=1
    else:m['source_sha256']={}
    with pytest.raises(ValueError):probe.validate_capture_metadata(m,i,s,p,59)


def test_original_strides_and_represented_bytes_rebuilt_on_cpu():
    value=torch.arange(48).reshape(1,4,3,4).to(torch.bfloat16)
    shape=list(value.shape);stride=[48,4,16,1]
    result=probe.rebuild(torch,value,dict(shape=shape,stride=stride),'cpu')
    assert list(result.stride())==stride
    torch.testing.assert_close(result,value,rtol=0,atol=0)
    with pytest.raises(ValueError):probe.rebuild(torch,value.float(),dict(shape=shape,stride=stride),'cpu')


def test_interior_local_head14_includes_its_complete_KV_group():
    local=probe.selection_for(32212,16,1024)
    assert local['kv_heads']==[0,7] and local['query_heads']==[0,1,14,15]
    global_selection=probe.selection_for(32212,4,None)
    assert global_selection['kv_heads']==[0] and global_selection['query_heads']==list(range(8))
    assert probe.PREDECLARED_POLICY['max_representation_excess_over_RMS_max']==.25


def test_group_reference_concatenation_uses_actual_group_operands(monkeypatch):
    calls=[]
    def fake_reference(torch,q,k,v,go,positions,window):
        calls.append((q[:,0,0].tolist(),k[0,0].item(),go[0,:,0].tolist()))
        return {n:torch.zeros((q.shape[0] if n in ('Y','gQ') else 1,len(positions),1)) for n in ('Y','gQ','gK','gV')}
    monkeypatch.setattr(probe,'selected_reference',fake_reference)
    q=torch.arange(32).reshape(1,32,1,1).float();k=torch.arange(16).reshape(1,16,1,1).float()
    go=q.transpose(1,2)
    reference=probe.capture_reference(torch,q,k,k,go,dict(positions=[0],kv_heads=[0,7]),1024)
    assert calls==[([0.,1.],0.,[0.,1.]),([14.,15.],7.,[14.,15.])]
    assert reference['gQ'].shape[0]==4 and reference['gK'].shape[0]==2


def launch_metadata(tmp_path):
    worker=tmp_path/'worker';planpath=tmp_path/'plan.json';entry=str(tmp_path/'entry.py')
    source={str(planpath):'plan','source.py':'source'}
    command=['python',entry,'--plan',str(planpath),'--output','{output}']
    actual=[arg.replace('{output}',str(worker)) for arg in command]
    job=dict(label='diagnostic',command=command,source_sha256=source,gpus=list(range(6)))
    plan=dict(job_label='diagnostic',source_sha256={'source.py':'source'},GPU_UUIDs=['uuid']*6)
    closure=dict(label='diagnostic',command=actual,gpus=list(range(6)))
    outer=dict(job_sha256='job',source_sha256=source,command=actual,gpus=list(range(6)),uuids=['uuid']*6,pid=101)
    inner=dict(command=[str(probe.HERE.parents[1]/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6',entry,'--rank','--plan',str(planpath),'--output',str(worker)],plan_sha256='plan',controller_pid=101)
    return job,closure,outer,inner,plan,'job','plan',worker


def test_exact_queue_controller_torchrun_source_join(tmp_path):
    assert probe.validate_launch_join(*launch_metadata(tmp_path))


@pytest.mark.parametrize('failure',['job_digest','outer_command','inner_command','plan_digest','controller_pid','sources'])
def test_launch_identity_mismatch_fails_closed(tmp_path,failure):
    args=list(launch_metadata(tmp_path));job,closure,outer,inner,plan=args[:5]
    if failure=='job_digest':outer['job_sha256']='other'
    elif failure=='outer_command':outer['command']=['other']
    elif failure=='inner_command':inner['command']=['other']
    elif failure=='plan_digest':inner['plan_sha256']='other'
    elif failure=='controller_pid':inner['controller_pid']=202
    else:outer['source_sha256']={}
    with pytest.raises(ValueError):probe.validate_launch_join(*args)

@pytest.mark.parametrize('variant',probe.VARIANTS)
def test_variant_identities_without_fixture_reads(variant):
    provider, identities = probe.variant_sources(variant)
    assert provider.name == 'large_sft_' + variant + '_attention.py'
    assert provider.exists() and identities


def test_semantic_native_length_only_inverse():
    core, pointwise, _ = probe.native.provider_sources()
    changed = probe.semantic_native_sources(core,pointwise)
    for original, rendered in zip((core,pointwise),changed):
        assert rendered.replace(repr((1,13,129,*probe.native.LENGTHS)),repr(probe.native.LENGTHS)) == original
    with pytest.raises(ValueError):
        probe.semantic_native_sources(core.replace(repr(probe.native.LENGTHS),'()'),pointwise)


def test_semantic_wiring_fresh_nonzero_and_separate_arms(monkeypatch):
    seen=[]
    class Backend:
        def forward(self,q,k,v,window):
            return v.repeat_interleave(8,dim=1).transpose(1,2).clone()
        def vjp(self,q,k,v,go,window):
            seen.append((q.shape[2],int(go.count_nonzero())))
            dv=go.transpose(1,2).reshape(1,4,8,q.shape[2],2).sum(2).to(torch.bfloat16)
            return torch.zeros_like(q),torch.zeros_like(k),dv
    def reference(torch,q,k,v,go,selection,window):
        b=Backend();out=(b.forward(q,k,v,window),*b.vjp(q,k,v,go,window))
        return {n:probe.numeric.select_samples(x,n,selection).double() for n,x in zip(('Y','gQ','gK','gV'),out)}
    monkeypatch.setattr(probe,'capture_reference',reference)
    q=torch.zeros(1,32,129,2,dtype=torch.bfloat16)
    k=v=torch.ones(1,4,129,2,dtype=torch.bfloat16)
    result=probe.semantic_checks(torch,q,k,v,None,dict(native=Backend(),candidate=Backend()))
    assert set(result)=={'native','candidate'}
    for arm in result.values():
        assert [(c['length'],c['sparse']) for c in arm['cases']]==[(13,False),(13,True),(129,False),(129,True)]
        assert all(c['incoming_nonzero']>0 and c['zero_incoming_pass'] for c in arm['cases'])
        assert arm['singleton']['incoming_nonzero']>0 and arm['passed']
    assert any(count==0 for length,count in seen)


def test_optional_warm_timing_dispatch():
    calls=[]
    class Backend:
        def forward(self,*args): calls.append('forward');return object()
        def vjp(self,*args): calls.append('vjp');return object()
    def measure(name,call):
        call()
        return dict(seconds=1. if name.endswith('_0') else 3.,peak_bytes=12)
    backends=dict(native=Backend(),candidate=Backend())
    assert probe.warm_timings(backends,None,None,None,None,None,0,measure)=={}
    assert not calls
    result=probe.warm_timings(backends,None,None,None,None,None,2,measure)
    assert calls==['forward','forward','vjp','vjp']*2
    for arm in result.values():
        assert all(row['median_seconds']==2. and row['peak_allocated_bytes']==12 for row in arm.values())
    with pytest.raises(ValueError):probe.warm_timings(backends,None,None,None,None,None,1,measure)


def test_forward_bit_comparison_detects_signed_zero_and_one_ulp():
    value=torch.tensor([0.,1.,-2.],dtype=torch.bfloat16)
    original=value.clone()
    assert probe.forward_bit_comparison(torch,value,original)['passed']
    changed=value.clone();changed[0]=-0.;changed.view(torch.int16)[1]+=1
    report=probe.forward_bit_comparison(torch,changed,value)
    assert report==dict(elements=3,different_BF16_bit_patterns=2,passed=False)
    assert torch.equal(value.view(torch.int16),original.view(torch.int16))

"""CPU-only E2B header join and minimal native-generation profiler preparation."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
OUT=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v2.json'
PRIOR=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v1.json'
E2B=B/'unsloth-E2B-model-metadata-v1'

def ref(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def bind_generation_profile(torch,model,result,trace_path):
    """One isolated diagnostic only; install after preheldout, before training entry."""
    owners=[m for m in model.modules() if m.__class__.__name__=='Gemma4TextModel'];assert len(owners)==1
    owner=owners[0];original_forward=owner.forward;original_generate=model.generate
    profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,profile_memory=False,with_stack=False,with_flops=False)
    state=dict(attempted=False,active=False,calls=[],restored=False,soft_stop_seconds=30,maximum_calls=32,
        diagnostic_only=True,scope='Native first training-generation trace including prefill/compile/decode. Stop after at most32 completed model calls or first return after30s. Profiler has overhead and may synchronize; no controlled throughput/MFU promotion.')
    result['generation_profile']=state
    def restore():
        if state['restored']:return
        assert owner.forward is observed_forward and model.generate is observed_generate
        owner.forward=original_forward;model.generate=original_generate;state['restored']=True
    def stop():
        if not state['active']:return
        state['active']=False
        try:profiler.stop()
        finally:restore()
        profiler.export_chrome_trace(str(trace_path))
        size=trace_path.stat().st_size;state['trace_bytes']=size
        assert 0<size<=16*2**20, 'Retain oversize trace as failed capture; never silently truncate'
    def observed_forward(*args,**kwargs):
        if not state['active']:return original_forward(*args,**kwargs)
        started=time.monotonic_ns();value=original_forward(*args,**kwargs)
        shapes={k:list(v.shape) for k,v in kwargs.items() if k in ('input_ids','inputs_embeds','attention_mask','position_ids') and hasattr(v,'shape')}
        cache=kwargs.get('past_key_values');layers=getattr(cache,'layers',None)
        state['calls'].append(dict(start_ns=started,end_ns=time.monotonic_ns(),input_shapes=shapes,
            cache_class=type(cache).__module__+'.'+type(cache).__qualname__ if cache is not None else None,
            cache_layer_classes=[type(x).__name__ for x in layers] if isinstance(layers,(list,tuple)) else None,
            offloading=getattr(cache,'offloading',None),scope='Python shapes/classes only; no tensor.item/copy; preparation shape does not prove all native body work.'))
        if len(state['calls'])>=32 or time.monotonic()-state['began']>=30:stop()
        return value
    def observed_generate(*args,**kwargs):
        assert not state['attempted'];state.update(attempted=True,active=True,began=time.monotonic())
        try:
            profiler.start()
            return original_generate(*args,**kwargs)
        finally:
            if state['active']:stop()
    owner.forward=observed_forward;model.generate=observed_generate
    return restore

def prepare():
    assert os.sched_getaffinity(0)=={43} and not OUT.exists()
    prior_source=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v1.py'
    spec=importlib.util.spec_from_file_location('_protected_sustained1',prior_source);prior_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior_module)
    d=copy.deepcopy(json.loads(PRIOR.read_text()));header_path=E2B/'model.safetensors.header.json';header=json.loads(header_path.read_text())
    manifest=json.loads((E2B/'manifest.json').read_text());assert manifest['tensor_payload_read_bytes']==0 and manifest['header_only']
    assert ref(E2B/'manifest.json')['sha256']=='38826d0493f91ae7bf647e5f0ebe05008a75c5ff3addae0e87cfa066fba86673'
    assert ref(header_path)['sha256']==manifest['files']['model.safetensors']['export_sha256']
    # Same actual TF5.8 constructors as v1; E2B shared tail omits K/V matrices.
    class Module:
        def __init__(self):pass
    class Linear:
        def __init__(self,k,n,bias=False):self.k=k;self.n=n
    source=prior_module.MODEL_SOURCE.read_text();classes=[prior_module.node(source,n) for n in ('Gemma4TextMLP','Gemma4TextAttention')]
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+classes,type_ignores=[]);ast.fix_missing_locations(tree)
    scope=dict(nn=SimpleNamespace(Module=Module,Linear=Linear),Gemma4RMSNorm=lambda *a,**k:None,ACT2FN={'gelu_pytorch_tanh':None})
    exec(compile(tree,str(prior_module.MODEL_SOURCE)+':actual-E2B-header-join','exec'),scope)
    cfg=json.loads(prior_module.CONFIGS['E2B'].read_text())['text_config'];c=SimpleNamespace(**cfg);total=0;count=0
    def match(name,N,K):
        row=header[name];assert row['dtype']=='BF16' and row['shape']==[N,K]
        assert row['data_offsets'][1]-row['data_offsets'][0]==2*N*K
        return 2*N*K
    for i in range(c.num_hidden_layers):
        for kind,group in [('Gemma4TextAttention','self_attn'),('Gemma4TextMLP','mlp')]:
            for name,value in vars(scope[kind](c,i)).items():
                if isinstance(value,Linear):total+=match(f'model.language_model.layers.{i}.{group}.{name}.weight',value.n,value.k);count+=1
        total+=match(f'model.language_model.layers.{i}.per_layer_input_gate.weight',c.hidden_size_per_layer_input,c.hidden_size)
        total+=match(f'model.language_model.layers.{i}.per_layer_projection.weight',c.hidden_size,c.hidden_size_per_layer_input)
    total+=match('model.language_model.per_layer_model_projection.weight',c.num_hidden_layers*c.hidden_size_per_layer_input,c.hidden_size)
    total+=match('model.language_model.embed_tokens.weight',c.vocab_size,c.hidden_size)
    assert count==205 and 'lm_head.weight' not in header
    assert total==d['conditional_decode_inventory']['E2B']['conditional_base_matrix_stream_bytes']
    inv=d['conditional_decode_inventory']['E2B'];inv['E2B_original_header_join_qualified']=True
    inv['source_header_join']=dict(header=ref(header_path),manifest=ref(E2B/'manifest.json'),active205_decoder_plus71_PLE_projection_and_tied_head_shapes_checked=True,
        active_matrix_BF16_bytes=total,excluded_PLE_lookup_table_BF16_bytes=match('model.language_model.embed_tokens_per_layer.weight',c.vocab_size,c.num_hidden_layers*c.hidden_size_per_layer_input),
        tied_head_checkpoint_representation='Only embed_tokens.weight stored; tied fullhead dense credit once. Actual runtime alias still must be checked.')
    # Minimal lifecycle proof consumes the actual helper without importing a framework.
    order=[]
    class Profiler:
        def start(self):order.append('start')
        def stop(self):order.append('stop')
        def export_chrome_trace(self,path):order.append('export')
    fake=SimpleNamespace(profiler=SimpleNamespace(profile=lambda **kw:Profiler(),ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA')))
    returned=object();owner=type('Gemma4TextModel',(),{})();original=lambda *a,**k:returned;owner.forward=original
    def generate(*a,**k):
        for _ in range(40):assert owner.forward(input_ids=SimpleNamespace(shape=(2,1))) is returned
        return returned
    model=SimpleNamespace(modules=lambda:[owner],generate=generate);result={}
    class Trace:
        def __str__(self):return 'CPU-fixture-trace-not-created'
        def stat(self):return SimpleNamespace(st_size=123)
    bind_generation_profile(fake,model,result,Trace())
    assert model.generate() is returned and owner.forward is original and model.generate is generate
    assert order==['start','stop','export'] and len(result['generation_profile']['calls'])==32
    d.update(schema='baseline32k_unsloth103_functional_to_sustained_PREP_v2',protected_v1=ref(PRIOR),
        status='BOTH_NATIVE_HEADER_SHAPE_JOINS_AND_MINIMAL_PROFILE_LIFECYCLE_CPU_PROVED_RUNTIME_GATES_HELD',
        next_concrete_packet=dict(kind='Separate diagnostic first-training-generation profile, before sustained controlledcomparison',
            observer_helper=ref(Path(__file__).resolve()),helper='bind_generation_profile',placement='Install only after beforeheldout+initialcheckpoint, immediately before original trainer.train; existing guard/model/reward/sampler/objective unchanged. No capture of heldout as training.',
            consumer='Use actual functionalPASS same-model32Kcap/r32/G2/sharding worker nextversion. Stop on original complete audited stepboundary; profiler itself restores bothmethods after32calls. Parent/root GPU/CPU/AP/currentboot/sourcepin/cleanup unchanged.',
            changed_contract='Diagnostic instrumentation only. Same original parameters+return objects; no new forward, no tensor copies or perdecode item, no batch/pad/math change.',
            capture_calls=32,soft_capture_seconds=30,trace_max_MiB=16,additional_output_max_MiB=32,
            hard_lifetime='Root consumer total uses earnedstartup+one completegeneration/learning cycle+cleanup within separately frozen bound.30s is soft after-call profile stop, never interruption of nativeprefill.',
            runtime_holds=['Actual current Torch profiler source/API/import route pinned beforeadmission.', 'Actual functionalPASS and sourceguard restoration needed. Native graph fallback/compileprofile effects recorded, never inferred absent.',
                'Root exclusive matchedallocation and boundedmemory/disk/lease admission. Diagnostictimes not performancebaseline.', 'Actual source/cache/query/stream completeness needed for usefulMFU; profile trace alone not enough.']),
        next_sustained='Use v1 exact600 control delta afterfunctionalPASS+shortactualphase/cache/profile/counteroverhead screen. No new baseline objective/globalbatch; same actualallocation, original100LRschedule and naturalcontextoccupancy.',
        profiler_lifecycle_CPU_fixture=dict(passed=True,actual_helper_executed=True,original_generate_and_inner_forward_restored=True,same_return_object=True,exactly32_observed_calls=True,framework_GPU_Docker_calls=0))
    d['current_unknowns']=[x for x in d['current_unknowns'] if not x.startswith('E2B originalheader')]
    d['current_unknowns'].append('Actual tied-head alias/LoRA dtype-cast/cache/INT4 branch/compiled execution still unmeasured; source/header bytes are not actual DRAMtraffic.')
    for p in [Path(__file__).resolve(),PRIOR,prior_source,E2B/'manifest.json',header_path]:d['sources'][str(p)]=ref(p)
    OUT.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(dict(passed_CPU_preparation=True,source=ref(Path(__file__).resolve()),PREP=ref(OUT))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    if p.parse_args().prepare:prepare()
    else:print('{"default_off":true,"GPU_framework_Docker_AP_calls":0,"dispatch_allowed":false}')

"""Source-only inverse/readonly selector proof; seal a held current case1 capture."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];START=time.monotonic()


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def link(path):return {'path':str(path),'sha256':sha(path)}


def main():
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert resource.getrlimit(resource.RLIMIT_AS)[0]<=256*2**20
    sys.path.insert(0,str(HERE));path=HERE/'sft31_current_case1_local_capture_resume_20261009_v1.py'
    worker=load(path,'held_current_local_capture');ns=worker.namespace()
    assert ns['LENGTHS']==([1037,1025,1024,2047,2051,1023],) and ns['PLAN']==worker.AP
    assert ns['TOLERANCE']=={'output_relative_l2':.002,'gradient_relative_l2':.005,'cosine_min':.99998,'max_error_over_reference_rms_max':.05}
    assert ns['rank_run'].__globals__['_Capture'] is worker.Capture
    assert 'setrlimit' not in ns['rank_run'].__code__.co_names
    source=ROOT/'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py'
    native=source.read_text();changed=worker.attention_source(native)
    assert changed.replace(worker.ATTENTION_AFTER,worker.ATTENTION_BEFORE,1)==native
    original_class=next(n for n in ast.parse(native).body if isinstance(n,ast.ClassDef) and n.name=='_ReleasedInputsBackward')
    updated_class=next(n for n in ast.parse(changed).body if isinstance(n,ast.ClassDef) and n.name=='_ReleasedInputsBackward')
    old_body=next(n for n in original_class.body if isinstance(n,ast.FunctionDef) and n.name=='backward')
    new_body=next(n for n in updated_class.body if isinstance(n,ast.FunctionDef) and n.name=='backward')
    helper_calls=[n for n in ast.walk(new_body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Name) and n.value.func.id=='_capture_attention_leaf']
    assert len(helper_calls)==1
    for parent in ast.walk(new_body):
        for attr in ('body','orelse','finalbody'):
            value=getattr(parent,attr,None)
            if isinstance(value,list):setattr(parent,attr,[n for n in value if n is not helper_calls[0]])
    assert ast.dump(old_body,include_attributes=False)==ast.dump(new_body,include_attributes=False),'Original once-differentiable reverse math AST changed'
    fake=SimpleNamespace(bfloat16='BF16',float32='F32')
    capture=worker.Capture(fake,['backward'],4,'candidate');observed=[]
    capture.observe=lambda name,t,keep=False:observed.append((name,t,keep))
    q=SimpleNamespace(shape=(1,4,1024,512),dtype='BF16');k=SimpleNamespace(shape=(1,1,2048,512),dtype='F32');v=SimpleNamespace(shape=k.shape,dtype='F32')
    capture.attention_leaf(q,k,v,1024,0,None,1.,20,24,q)
    assert capture.active and len(observed)==4 and all(r[2] for r in observed)
    assert capture.gradient('readonly')(q) is None and observed[-1][0]=='readonly'
    capture.attention_leaf(q,k,v,0,0,None,1.,20,24,q);assert capture.active is False
    capture.rank=3;capture.attention_leaf(q,k,v,1024,0,None,1.,20,24,q);assert capture.active is False
    assert 'torch' not in sys.modules
    proc={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            key,value=line.split(':',1);proc[key+'_bytes']=int(value.split()[0])*1024
    proof=HERE/(worker.STEM+'source-proof-v1.json')
    write(proof,{'status':'CURRENT_FRESH_CASE1_LOCAL_CAPTURE_SOURCE_INVERSE_PASS_RUNTIME_HELD',
        'current_component_inverse':True,'fresh_case':1,'case1_seeds':'Original203+rank; original represented synthetic BF16 inputs/incoming, allsix original unequal lengths, common initial loaded state.',
        'original_tolerances_unchanged':ns['TOLERANCE'],'original_once_differentiable_attention_reverse_AST_unchanged_except_readonly_helper':True,
        'original_methods_and_saved_tensor_unpack_count_preserved':True,'mock_hook_returns_None_and_fixed_selector_positive_negative':True,
        'actual_input_capture':'Allsix current q_norm/rotary full-value hashes and local pre-reduce LoRA arrays. Rank4 global queryheads20:24/tile1024:2048/KVhead2 keys0:2048 actual represented q/k/v/mask/incoming; efficient FP32 gQ before BF16 cast and actual BF16 cos/sin/rotary incoming selected arrays.',
        'no_extra_weight_gather_or_math_call':True,'per_rank_retained_tensor_cap_bytes':128*2**20,'all12_rank_payload_cap_bytes':2**30,
        'clock_order_limit':'Observer event order/CPU monotonic timestamps and host clones are diagnostics; CPU copies perturb scheduling. Exact incoming-input binding is required before reference reuse.',
        'higher_precision_assessed':False,'fullmodel_owner_promotion':False,'training_quality':'UNMEASURED',
        'CPU':{'affinity':sorted(os.sched_getaffinity(0)),'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
            'inherited_ru_maxrss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,**proc,
            'seconds':time.monotonic()-START,'framework_imports':0,'GPU_calls':0,'tensor_payload_reads':0}})
    oldprep=HERE/'sft31-ignored-frozen-two-layer-resume-20261009-preparation-v2.json';inherited=read(oldprep)
    sources=dict(inherited['source_sha256'])
    paths=[path,Path(__file__).resolve(),proof,worker.BASE,oldprep,
        HERE/'sft31-current-two-layer-numerical-decision-resume-20261009-v1.json',
        HERE/'sft31_current_numerical_decision_resume_20261009_v1.py',
        HERE/'sft31-attention-tail-source-localization-plan-v1.json',source,
        ROOT/'grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py']
    current_CPU=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_ignored_frozen_two_layer_CPU_readout_resume_20261009_v2'
    paths.extend([current_CPU/'worker/result.json',current_CPU/'receipt.json',current_CPU/'job.json'])
    for p in paths:sources[str(p)]=sha(p)
    for p,digest in sources.items():assert sha(p)==digest,'Current source closure changed: '+p
    prep={**inherited,'schema':'held_current_case1_local_pre_reduction_attention_rotary_capture_v1',
        'default_off':True,'dispatch_allowed':False,'source_sha256':sources,
        'status':'SOURCE_READY_CURRENT_LOCAL_NUMERICAL_REFERENCE_OPERANDS_UNQUALIFIED',
        'new_decision':'Locate first current local divergence before gradient reduction and retain exact affected attention/RoPE operands before any accuracy or fullmodel-owner decision.',
        'case_selection':{'original_case':1,'lengths':[1037,1025,1024,2047,2051,1023],'input_requires_grad':False,
            'original_seeds':[203,204,205,206,207,208],'original_common_initial_state':True,'fresh_rank_group_per_mode':True},
        'capture_limits':{'per_rank_payload_bytes':128*2**20,'whole_component_bytes':2**30,
            'rank_AS_policy':'Unchanged inherited GPU VA; no hardAS cap','CPU':18,'RSS_bytes':48*2**30,
            'Torch_peak_bytes_per_GPU':5*2**30,'NVML_increment_MiB_per_GPU':8192,'controller_seconds':280,'queue_seconds':300},
        'cost_decision':'Current two-layer pair cost48.676s. Capture one fresh case1 per implementation with existing loader/owner topology, no full60 model/no extra frozen-weight gather. Metadata cannot supply missing local inputs. Selected saved head-group/tile enables later bounded singleGPU FP64/repeatability diagnostic without repeating training.',
        'original_numerical_gate':False,'accuracy_qualified':False,'training_quality':'UNMEASURED','performance_claim':False,
        'root_binding':'Protected prep unchanged except flags/source map; add root_source_admission. AP sources=heldsources+heldprepPIN+reviewPIN; MF adds admittedAPpin.'}
    write(worker.PREP,prep)
    mf=HERE/(worker.STEM+'manifest-v1.json')
    write(mf,{'label':'sft31_current_case1_local_capture_resume_20261009_v1','kind':'performance','gpus':list(range(6)),
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(path),'--run','--plan',str(worker.AP),'--output','{output}'],
        'cpu_threads':18,'worker_threads':3,'max_ram_gib':48,'max_gpu_memory_mib':{str(i):8192 for i in range(6)},
        'timeout_seconds':300,'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
        'decision':prep['new_decision'],'hold_reason':'Root source admission and exclusive GPU0–5; original gate remains false.',
        'source_sha256':{**sources,str(worker.PREP):sha(worker.PREP)}})
    ready=HERE/(worker.STEM+'ready-v1.json');write(ready,{'status':'HELD_CURRENT_FRESH_CASE1_LOCAL_CAPTURE_READY',
        'preparation':link(worker.PREP),'manifest':link(mf),'worker':link(path),'proof':link(proof),
        'source_count':len(sources),'source_archive_bytes':sum(Path(p).stat().st_size for p in sources),
        'resources':prep['capture_limits'],'root_binding':prep['root_binding'],
        'original_gate_unchanged':True,'actual_capture_and_high_precision_reference_assessed':False})
    print(json.dumps({'ready':str(ready),'sha256':sha(ready),'worker_SHA':sha(path),'CPU_seconds':time.monotonic()-START}))


if __name__=='__main__':main()

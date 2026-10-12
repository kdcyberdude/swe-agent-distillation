"""CPU-only metadata-facade checks; no native GPU or memory qualification."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types

HERE=Path(__file__).parent
CANDIDATE=HERE/'baseline32k-large-first-prefill-memory-witness-candidate-v1.py'
OUTPUT=HERE/'baseline32k-large-first-prefill-memory-witness-CPUproof-v1.json'
checks=[]
def check(name, condition):
    assert condition, name
    checks.append(name)
class Tensor:
    def __init__(self, shape=(2,31488,5376), dtype='torch.bfloat16'):
        self.shape=shape;self.dtype=dtype;self.device='cuda:0';self.layout='torch.strided'
    def stride(self):
        result=[];n=1
        for x in reversed(self.shape):result.insert(0,n);n*=x
        return tuple(result)
    def untyped_storage(self):return types.SimpleNamespace(nbytes=lambda:2*__import__('math').prod(self.shape))
class Cuda:
    def __init__(self):self.calls=[]
    def read(self, i):self.calls.append(i);return 12345
    memory_allocated=read;memory_reserved=read;max_memory_allocated=read;max_memory_reserved=read
spec=importlib.util.spec_from_file_location('passive_witness',CANDIDATE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=CANDIDATE.read_bytes();tree=ast.parse(raw)
check('candidate_at_most_100_lines',len(raw.splitlines())<=100)
check('no_framework_import',not any(isinstance(n,(ast.Import,ast.ImportFrom)) and ('torch' in ast.unparse(n) or 'triton' in ast.unparse(n)) for n in ast.walk(tree)))
check('no_sync_values_reduction_or_counter_reset',not any(isinstance(n,ast.Attribute) and n.attr in ('synchronize','cpu','item','sum','max','reset_peak_memory_stats') for n in ast.walk(tree)))
check('default_off_without_supplied_runtime',m.install(None,None,None,None,None)() is None)
with tempfile.TemporaryDirectory() as directory:
    registry={};calls=[];cuda=Cuda();compile_state=[False]
    torch=types.SimpleNamespace(cuda=cuda,compiler=types.SimpleNamespace(is_compiling=lambda:compile_state[0]))
    def native(module,q,k,v,mask,*args,**kwargs):
        calls.append((module,q,k,v,mask,args,kwargs))
        return q,None
    registry['sdpa']=native
    Attention=type('Gemma4TextAttention',(),{})
    def layer(sliding,idx):
        obj=Attention();obj.is_sliding=sliding;obj.layer_idx=idx
        def forward(hidden_states,position_embeddings,attention_mask,**kwargs):
            q=Tensor((2,32,hidden_states.shape[-2],512));k=Tensor((2,4,32511,512))
            return registry['sdpa'](obj,q,k,k,attention_mask,**kwargs)
        obj.forward=forward;return obj
    owned=[layer(True,0),layer(False,5),layer(True,1)]
    originals=[x.forward for x in owned];model=types.SimpleNamespace(modules=lambda:iter(owned))
    path=Path(directory)/'first.json';restore=m.install(torch,model,registry,path,[0,1,2,3,4,5],enabled=True)
    hidden=Tensor();mask=Tensor((2,1,31488,32511),'torch.bool');marker=object()
    for obj in owned[:2]:obj.forward(hidden,marker,mask,scaling=1.0,marker=marker)
    result=json.loads(path.read_text())
    check('eight_events_four_each',len(result['events'])==8 and all(sum(e['group']==g for e in result['events'])==4 for g in ('global','local')))
    check('exact_actual_qkv_and_mask_shapes',result['events'][1]['tensors']['query']['shape']==[2,32,31488,512] and result['events'][1]['tensors']['mask']['shape']==[2,1,31488,32511])
    check('allocator_scope_all_admitted_ids',all([x['device'] for x in e['allocator']]==list(range(6)) for e in result['events']))
    check('unchanged_kwargs_and_mask_object',all(c[4] is mask and c[6]['marker'] is marker for c in calls))
    reads=len(cuda.calls);owned[0].forward(hidden,marker,mask);owned[2].forward(hidden,marker,mask)
    registry['sdpa'](layer(False,99),hidden,hidden,hidden,mask)
    check('later_prefill_and_unowned_delegate_without_counters',len(cuda.calls)==reads and len(json.loads(path.read_text())['events'])==8)
    restore();check('exact_all_instance_and_registry_restoration',registry['sdpa'] is native and all(x.forward is f for x,f in zip(owned,originals)))
    check('closed_metadata_and_bound',json.loads(path.read_text())['closed'] and path.stat().st_size<=65536)
    for label,compiled,q_len in [('decode',False,1),('compiled',True,31488)]:
        one=layer(False,2);p=Path(directory)/(label+'.json');compile_state[0]=compiled
        undo=m.install(torch,types.SimpleNamespace(modules=lambda:iter([one])),registry,p,[0],enabled=True)
        reads=len(cuda.calls);one.forward(Tensor((2,q_len,5376)),marker,mask);undo()
        check(label+'_bypass_no_events_or_counter_queries',not json.loads(p.read_text())['events'] and len(cuda.calls)==reads)
    compile_state[0]=False
    failure=RuntimeError('native SDPA failure');one=layer(False,3)
    def failing(*args,**kwargs):raise failure
    registry['sdpa']=failing;p=Path(directory)/'failed.json'
    undo=m.install(torch,types.SimpleNamespace(modules=lambda:iter([one])),registry,p,[0],enabled=True)
    try:one.forward(hidden,marker,mask)
    except RuntimeError as error:check('original_exception_identity',error is failure)
    result=json.loads(p.read_text());check('entry_flushed_and_first_failure_preserved',len(result['events'])==2 and result['failure']['stage']=='sdpa_router' and not result['closed'])
    undo();check('failure_path_restores_owned_sources',registry['sdpa'] is failing)
    bad=layer(False,4);p=Path(directory)/'metadata-error.json';registry['sdpa']=native
    undo=m.install(torch,types.SimpleNamespace(modules=lambda:iter([bad])),registry,p,[0],enabled=True)
    broken=Tensor();broken.stride=lambda:('symbolic',)
    bad.forward(broken,marker,mask);undo()
    check('unknown_metadata_not_native_math_failure',json.loads(p.read_text())['metadata_errors'][0]['stage']=='attention_entry')
import sys
sys.path.insert(0,str(HERE/'rl32k_baseline_audit_20261012'))
observer=HERE/'baseline32k-large-native-placement-observer-candidate-v1.py'
spec=importlib.util.spec_from_file_location('original_placement_observer',observer)
observer_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer_module)
rendered,_,_=observer_module.render_worker()
check('pinned_original_rendered_worker',hashlib.sha256(rendered.encode()).hexdigest()=='425191b5b781cbde1521efaa913f06f259b3ec1c3092f0c4ce1c83c01880ade8')
pairs=[(';measurement_observer=None;restore_attention=None',';measurement_observer=None;restore_attention=None;restore_prefill_memory=None'),
    ('            train_result=trainer.train()', '            from first_prefill_memory_witness import install as install_prefill_memory\n            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS\n            restore_prefill_memory=install_prefill_memory(torch,model,ALL_ATTENTION_FUNCTIONS,OUTPUT.parent/"first-prefill-memory.json",list(range(len(UUIDS))),enabled=True)\n            train_result=trainer.train()'),
    ('        if restore_attention is not None:restore_attention()', '        if restore_prefill_memory is not None:restore_prefill_memory()\n        if restore_attention is not None:restore_attention()')]
changed=rendered
for before,after in pairs:
    assert changed.count(before)==1;changed=changed.replace(before,after,1)
compile(changed,'<future metadata-only first-prefill consumer>','exec')
inverse=changed
for before,after in reversed(pairs):
    assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
check('future_consumer_exact_whole_inverse',inverse==rendered)
model_source=HERE.parent.parent/'results/training_perf/rl32k-longbench-small-pilot-v5/work/unsloth_compiled_cache/unsloth_compiled_module_gemma4.py'
model_text=model_source.read_text();model_tree=ast.parse(model_text)
helper=next(n for n in model_tree.body if isinstance(n,ast.FunctionDef) and n.name=='Gemma4TextAttention_forward')
check('actual_prefill_disabled_native_helper_and_registry_seam',ast.unparse(helper.decorator_list[0])=='torch_compiler_disable_unless_decode' and 'ALL_ATTENTION_FUNCTIONS.get_interface' in ast.unparse(helper))
output=dict(schema='baseline32k_first_prefill_CPUproof_v1',passed=True,checks=checks,
    candidate_sha256=hashlib.sha256(raw).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    no_framework_import=True,no_GPU_calls=True,native_GPU_compiler_memory_and_numeric_qualification=False,
    opaque_compiled_paths_coverage='unknown',consumer_integration_pairs=pairs,rendered_native_sha256=hashlib.sha256(rendered.encode()).hexdigest(),scope='CPU metadata facades and unchanged call identity only')
OUTPUT.write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(checks),candidate_sha256=output['candidate_sha256'])))

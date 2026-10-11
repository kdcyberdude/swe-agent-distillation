"""Independent source-only B1 actor review; no actor or tensor execution."""
import ast
import builtins
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace as NS

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
P='e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'
R='e2b-grpo-B1-base-gemv-fusion-actor-independent-resume-20261011-'
CACHE={}
BYTES=0
def read(path):
    global BYTES
    path=Path(path).resolve()
    if path not in CACHE:
        assert not path.is_relative_to(ROOT/'models') and not path.is_relative_to(ROOT/'benchmarks/results')
        assert path.suffix not in ('.so','.bin','.safetensors')
        size=path.stat().st_size;assert size<=2**21 and BYTES+size<=32*2**20
        CACHE[path]=path.read_bytes();BYTES+=size
    return CACHE[path]
def pin(path):
    path=Path(path).resolve();raw=read(path)
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path,name):
    m=ModuleType(name);m.__file__=str(path);sys.modules[name]=m
    exec(compile(read(path),str(path),'exec'),vars(m));return m

def flow(binding,cases,source):
    """Execute unchanged nested implementation with descriptor-only collaborators."""
    calls=[];device=NS(type='cuda',index=0)
    class T:
        def __init__(self,shape,dtype='torch.bfloat16',value=None,label='tensor'):
            self.shape=shape;self.dtype=dtype;self.device=device;self.value=value;self.label=label
        def is_contiguous(self):return True
        def __getitem__(self,index):
            assert index==(slice(None),0);return T((2,self.shape[2],32),value=deepcopy(self.value),label=self.label)
        def to(self,dtype):assert dtype=='torch.int64';calls.append('slot_dtype');return self
        def reshape(self,*shape):self.shape=shape;return self
        def item(self):assert self.device.type=='cpu';return self.value
        def copy_(self,other):self.value=deepcopy(other.value);calls.append('copy_'+self.label);return self
        def add_(self,n):self.value+=n;calls.append('ordinal');return self
    case=cases[0];_,k,widths,_=case
    base=NS(weight=T((sum(widths),k)),prefix='model.layers.0.self_attn.qkv_proj',tp_size=1,
        quant_method=type('UnquantizedLinearMethod',(),{})())
    layer=type('MergedQKVParallelLinearWithLoRA',(),{})();layer.base_layer=base
    layer._enable_aux_cuda_stream=False;layer.lora_config=NS(fully_sharded_loras=False,specialize_active_lora=True)
    layer.output_slices=widths;layer.lora_a_stacked=tuple(T((2,1,32,k)) for _ in widths)
    layer.lora_b_stacked=tuple(T((2,1,n,32),value=[(i,0),(i,1)],label='B'+str(i)) for i,n in enumerate(widths))
    slot=T((1,),dtype='torch.int64',value=1);flag=T((1,),value=False);flag.device=NS(type='cpu',index=None)
    active=T((1,),value=1);active.device=NS(type='cpu',index=None)
    meta=(slot,)+tuple(T((1,),dtype='torch.int64',value=i) for i in range(1,5))+(flag,active)
    def shrink(scratch,x,a,scale):
        assert a is layer.lora_a_stacked and scale==1.0;calls.append('native_shrink');scratch.value='native FP32 scratch'
    layer.punica_wrapper=NS(token_mapping_meta=NS(meta_args=lambda m,s:meta),add_shrink=shrink)
    def cat(parts,dim):
        assert dim==1;calls.append('current_B_cat');return T((2,sum(widths),32),value=[p.value for p in parts])
    def index_select(parts,dim,mapping):
        assert dim==0 and mapping is slot;calls.append('device_index_select')
        return T((1,sum(widths),32),value=[values[mapping.value] for values in parts.value])
    seen=[]
    def fused(selected,x,w,scratch,packed,out):
        assert selected==case and w is base.weight and scratch.value=='native FP32 scratch'
        seen.append(deepcopy(packed.value));calls.append('fused');out.value=tuple(packed.value)
    state={name:T((),value=0 if name=='ordinal' else None,label=name) for name in ('x','output','scratch','packed','ordinal')}
    state.update(B=[T((),label='B') for _ in widths],meta=[T((),label='meta') for _ in range(5)],active_cpu=T((),label='active_cpu'))
    counts=dict(eligible_calls=0,native_fallback_calls=0,lora_calls=0,base_only_calls=0)
    def fallback(row,x,bias):calls.append('original_native_fallback');counts['native_fallback_calls']+=1;return 'native'
    tree=ast.parse(source);install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    node=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='implementation')
    namespace=dict(layers={'qkv':dict(layer=layer,kind='lora')},case_for=binding.case_for,candidate=NS(CASES=cases),
        torch=NS(empty=lambda shape,**kw:T(shape,kw['dtype']),float32='torch.float32',bfloat16='torch.bfloat16',
            int64='torch.int64',cat=cat,index_select=index_select),counts=counts,capture_operands=True,
        states={'qkv':state},fused=fused,fallback=fallback)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(H/(P+'binding-v1.py')),'exec'),namespace)
    run=namespace['implementation'];x=T((1,k),value='actual represented x')
    run(x,'qkv');assert seen[-1]==[(i,1) for i in range(3)] and state['ordinal'].value==1
    assert calls.index('native_shrink')<calls.index('current_B_cat')<calls.index('device_index_select')<calls.index('fused')<calls.index('ordinal')
    for i,b in enumerate(layer.lora_b_stacked):b.value=[('updated',i,0),('updated',i,1)]
    slot.value=0;run(x,'qkv');assert seen[-1]==[('updated',i,0) for i in range(3)] and state['ordinal'].value==2
    before=len(seen);flag.value=True;assert run(x,'qkv')=='native' and len(seen)==before
    flag.value=False;assert run(T((2,k)),'qkv')=='native' and len(seen)==before
    assert counts==dict(eligible_calls=2,native_fallback_calls=2,lora_calls=2,base_only_calls=0)
    assert state['packed'].value==seen[-1] and state['B'][0].value==layer.lora_b_stacked[0].value
    return dict(actual_nested_implementation_executed=True,packing_generations=2,distinct_current_token_slots=2,
        native_fallback_controls=2,GPU_framework_or_tensor_calls=0)

def main():
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(120);sys.dont_write_bytecode=True
    started=time.monotonic()
    allowed={H/(R+'review-v1.json'),H/(R+'review-v1.md')};audited_read_bytes=0;audited_read_calls=0
    def audit(event,args):
        nonlocal audited_read_bytes,audited_read_calls
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();mode=args[1]
            if isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')):assert path in allowed,'No reserved or external writes'
            if isinstance(mode,str) and not any(c in mode for c in ('w','a','x','+')):
                assert not path.is_relative_to(ROOT/'models') and not path.is_relative_to(ROOT/'benchmarks/results')
                assert path.suffix not in ('.so','.bin','.safetensors'),'No payload/framework binary'
                if path.is_file():
                    size=path.stat().st_size;assert size<=2**21 and audited_read_bytes+size<=32*2**20
                    audited_read_bytes+=size;audited_read_calls+=1
        if event in ('subprocess.Popen','os.system'):raise AssertionError('No external runtime')
    sys.addaudithook(audit)
    preparation=json.loads(read(H/(P+'preparation-v1.json')));source_map=preparation['source_sha256']
    old=json.loads(read(preparation['predecessor_preparation']['path']));op=json.loads(read(preparation['operation_preparation']['path']))
    prior_path=H/'e2b-grpo-private-expand-actor-independent-resume-20261011-review-v1.json';prior=json.loads(read(prior_path))
    assert prior['source_review_passed'] is True and not prior['blockers']
    assert prior['reviewed_source_sha256']==old['source_sha256'] and len(old['source_sha256'])==126
    union={**old['source_sha256'],**op['source_sha256']}
    for key in set(old['source_sha256'])&set(op['source_sha256']):assert old['source_sha256'][key]==op['source_sha256'][key]
    for field in ('predecessor_preparation','operation_preparation','fusion_operation_readout','native_profile_diagnostic','predecessor_runtime','predecessor_worker'):
        ref=preparation[field];assert pin(ref['path'])==ref;union[ref['path']]=ref['sha256']
    for path,ref in preparation['added_source_pins'].items():assert pin(path)==ref;union[path]=ref['sha256']
    assert union==source_map and len(source_map)==154
    evidence=json.loads(read(preparation['fusion_operation_readout']['path']))
    assert evidence['passed'] is True and evidence['synthetic_represented_input_numerical_qualified'] is True
    assert evidence['actual_actor_operands_qualified'] is False and evidence['actor_performance_qualified'] is False
    proof_path=H/(P+'source-proof-v1.py');proof=load(proof_path,'_ind_B1_author_helpers')
    author=json.loads(read(H/(P+'source-proof-v1.json')));assert author['passed'] is True and author['source_map']==source_map
    binding=load(H/(P+'binding-v1.py'),'_ind_B1_binding');candidate=load(binding.CANDIDATE,'_ind_B1_candidate')
    assert pin(binding.CANDIDATE)['sha256']==binding.CANDIDATE_SHA and binding.install(None,None,None,None) is None
    assert candidate.make('native')=='native'
    selected,negatives=proof.descriptor_controls(binding,candidate.CASES);assert selected==6
    proof.constructor_controls(binding)
    source=read(H/(P+'binding-v1.py')).decode();flow_result=flow(binding,candidate.CASES,source)
    proof.dataflow_controls(source)
    worker=load(H/(P+'worker-v1.py'),'_ind_B1_worker');assert worker._inverse==worker._original
    runtime=read(H/(P+'runtime-v1.py')).decode();seams=json.loads(read(H/(P+'runtime-seams-v1.json')))
    inverse=runtime
    for before,after in reversed(seams['changes']):assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
    assert hashlib.sha256(inverse.encode()).hexdigest()==seams['original_sha256']
    runtime_tree=ast.parse(runtime)
    backends={}
    for n in runtime_tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BACKENDS' for t in n.targets):backends.update(ast.literal_eval(n.value))
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='BACKENDS.update':backends.update(ast.literal_eval(n.value.args[0]))
    for relative,digest in backends.items():
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'/relative
        assert source_map[str(path)]==digest==pin(path)['sha256']
    graph=worker.graph_provider();code,provenance=worker.fork_source(graph)
    packet=json.loads(read(preparation['retained_original_packet']['path']));argv=worker.actor_command(graph,packet)
    assert argv[argv.index('--worker-extension-cls')+1]==worker.EXTENSION and '--enforce-eager' not in argv
    assert 'e2b_decode_graph_head' in code and 'e2b_take_distribution_witness' in code and '_check_observation' in code
    assert runtime.index('_BINDING.baseline()')<runtime.index('_BINDING.numerical_gate()')
    assert "result['fusion_actual_operand_numerical'] = _BINDING.numerical_gate()" in ast.unparse(runtime_tree)
    assert "retirement='Process-private classes/Library/witness tensors retained until owned actor process exits'" in source
    assert "library.impl(OP,implementation,dispatch_key='CUDA')" in source and "torch.library.register_fake(NAMESPACE+'::'+OP)(fake)" in source
    assert "original_load(runner,*args,**kwargs);register(runner)" in source
    assert "base_rounded=base.to(tl.bfloat16).to(tl.float32)" in candidate.KERNEL_SOURCE
    assert "adapter=tl.sum(scratch*weight_b,1).to(tl.bfloat16).to(tl.float32)" in candidate.KERNEL_SOURCE
    # The native scratch cast/add boundaries and zero initialization are pinned primary installed source.
    vllm=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    shrink=read(vllm/'lora/ops/triton_ops/lora_shrink_op.py').decode()
    expand=read(vllm/'lora/ops/triton_ops/lora_expand_op.py').decode()
    assert 'output_tensor.zero_()' in shrink and 'CAST_TYPE = True' in expand
    gate=ast.unparse(next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='numerical_gate'))
    for token in ("ordinal > state['baseline']","packed.split(case[2])","torch.backends.cuda.matmul.allow_tf32 = False",
                  "torch.backends.cuda.matmul.allow_tf32 = previous","2 * k * e / (1 - k * e)","2 * 32 * e / (1 - 32 * e)"):
        assert token in gate
    saved=sys.argv
    try:
        for suffix in ('binding-v1.py','runtime-v1.py','worker-v1.py','prepare-v1.py'):
            path=H/(P+suffix);sys.argv=[str(path)];exec(compile(read(path),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    finally:sys.argv=saved
    assert not any(name in sys.modules for name in ('torch','triton','vllm','numpy','safetensors'))
    gates=dict(exact_154_source_union=True,complete_prior_126_review_join=True,unchanged_operation_qualified_candidate=True,
        actual_six_geometry_descriptor_and_fallback=True,late_constructor_success_failure_restoration=True,
        actual_current_B_packing_two_generations_and_two_token_slots=True,native_shrink_before_fused_epilogue=True,
        actual_copy_before_device_ordinal=True,installed_native_scratch_cast_and_add_boundaries=True,
        original_model_load_before_registry_and_process_lifetime=True,coherent_registered_CUDA_and_fake_source=True,
        original_actor_and_runtime_whole_source_inverses=True,original_graph_argv_RPC_request_path=True,
        post_request_GPU_ordinal_and_FP32_conditioning_gate=True,physical_defaultoff_all_four=True)
    record=dict(schema='independent_e2b_B1_base_epilogue_actor_source_review_v1',source_review_passed=True,blockers=[],
        created_utc=datetime.now(timezone.utc).isoformat(),reviewed_source_sha256=source_map,
        preparation=pin(H/(P+'preparation-v1.json')),author_proof=pin(H/(P+'source-proof-v1.json')),
        reused_actor_review=pin(prior_path),review_source=pin(__file__),gates=gates,focused=flow_result,
        selected_geometries=selected,negative_controls=negatives+2,private_actor_fork_sha256=provenance['private_fork_sha256'],
        eligible_source_scope='Root may prepare only represented_operands diagnostic after fresh exact current authority; no actual launch authorized by this review',
        inherited_source_map_scope='154 exact preparation keys published; inherited model/tokenizer and historical job metadata keys reused from reviewed126 map, not reopened',
        holds=preparation['holds'][1:],actual_registration_compiler_graph_numerics=False,actual_actor_gain_or_fit_qualified=False,
        whole_GRPO_cycle_or_quality_qualified=False,unprofiled_pair_eligible=False,
        resource=dict(CPU=45,CUDA_VISIBLE_DEVICES='',math_threads=1,seconds=time.monotonic()-started,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,physical_source_metadata_bytes=audited_read_bytes,
            physical_source_metadata_open_calls=audited_read_calls,explicit_cached_unique_source_metadata_bytes=BYTES,
            source_metadata_cap_bytes=32*2**20,RAM_cap_bytes=2**30,seconds_cap=120),
        actual_actions=dict(framework_GPU_model_header_tensor_DSO_raw_trace_archive_lease_queue_services=0))
    with (H/(R+'review-v1.json')).open('x') as f:f.write(json.dumps(record,indent=2,sort_keys=True)+'\n')
    with (H/(R+'review-v1.md')).open('x') as f:
        f.write('# B1 actor source review\n\nSOURCE PASS: 15 focused gates; '+str(negatives+2)+' descriptor/fallback negatives. The exact154-source PREP union joins the frozen126-source actor review and operation source/evidence. The actual nested registered implementation was executed with descriptor-only RAM collaborators: native shrink precedes packing; two current-B generations and two actual token slots reach the fused call; unsupported/no-LoRA paths return through original native fallback. Witness copies precede the device ordinal.\n\nThe private constructor/factory/RPC source preserves original native requests, graph observer, sampler/q/RNG, immutable model/adapter identities, ownership/resources and terminal cleanup through whole-source inverses. The represented-operand gate preserves native BF16 cast-before-add boundaries and compares both arms with TF32-disabled FP32 using the predeclared conditioning envelope, restoring TF32 in finally.\n\nOnly a future root-admitted represented-operand diagnostic is source-eligible. Actual Torch Library/fake dispatch, compiler/full graph, current geometry, post-request operand numerics, witness fit and cleanup still need runtime evidence. A fresh unprofiled pair remains held on its separately reviewed actual-operand prerequisite. This review grants no actor speedup, MFU, bandwidth, whole-cycle or quality promotion.\n\nNo framework, model/header/tensor/library, job payload, raw trace, source archive, lease, queue or service was read or invoked. Full154 map is published; inherited model/tokenizer and historical compact-job keys were joined from the frozen independent126 review without reopening them.\n')
    signal.alarm(0)
    print(json.dumps(dict(source_review_passed=True,gates=len(gates),negative_controls=negatives+2,bytes=BYTES,seconds=record['resource']['seconds'])))

if __name__=='__main__':main()

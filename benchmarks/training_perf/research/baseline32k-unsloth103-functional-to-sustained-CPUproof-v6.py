"""CPU-only actual-clone-context proof; imports no training frameworks."""
import ast,contextlib,hashlib,importlib.util,inspect,json,os,resource,signal,subprocess,sys,tempfile,time,types
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parents[1]/'results/training_perf'
HELPER=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v6.py'
OUT=H/'baseline32k-unsloth103-functional-to-sustained-CPUproof-v6.json'
TORCH=B/'unsloth103-profiler-source-v1/profiler.py';RL=B/'unsloth103-RL-wrapper-source-v1/rl.py'
def pin(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(p):
    spec=importlib.util.spec_from_file_location('_warmed_observer6',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class Tensor:
    def __init__(self):self.clones=0
    def clone(self):self.clones+=1;return ('native_clone',self,self.clones)
def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(1024*2**20,1024*2**20));signal.alarm(30)
    assert os.sched_getaffinity(0)=={44} and not OUT.exists()
    helper=load(HELPER);assert pin(TORCH)['sha256']==helper.PROFILER_SOURCE_SHA
    original_helper=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v5.py'
    revised_block="        row=dict(start_ns=began,end_ns=time.monotonic_ns(),native_return_ordinal=2+len(state['calls'])+1)\n        state['calls'].append(row)\n        try:\n            shapes={key:list(v.shape) for key,v in kwargs.items() if key in ('input_ids','inputs_embeds','attention_mask','position_ids') and hasattr(v,'shape')}\n            cache=kwargs.get('past_key_values');layers=getattr(cache,'layers',None)\n            row.update(input_shapes=shapes,cache_class=type(cache).__module__+'.'+type(cache).__qualname__ if cache is not None else None,\n                cache_layer_classes=[type(x).__name__ for x in layers] if isinstance(layers,(list,tuple)) else None,offloading=getattr(cache,'offloading',None))\n        except Exception as error:observer_error('forward_metadata',error)\n"
    prior_block="        shapes={key:list(v.shape) for key,v in kwargs.items() if key in ('input_ids','inputs_embeds','attention_mask','position_ids') and hasattr(v,'shape')}\n        cache=kwargs.get('past_key_values');layers=getattr(cache,'layers',None)\n        state['calls'].append(dict(start_ns=began,end_ns=time.monotonic_ns(),input_shapes=shapes,\n            native_return_ordinal=2+len(state['calls'])+1,cache_class=type(cache).__module__+'.'+type(cache).__qualname__ if cache is not None else None,\n            cache_layer_classes=[type(x).__name__ for x in layers] if isinstance(layers,(list,tuple)) else None,offloading=getattr(cache,'offloading',None)))\n"
    assert HELPER.read_text().replace(revised_block,prior_block,1)==original_helper.read_text()
    assert pin(RL)['sha256']=='ffdc3afe332bfa3304b7bcf293ee9dd590fbba3c0fcb4d7e8be2194851869d1c'
    tree=ast.parse(TORCH.read_text());base=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_KinetoProfile')
    prepare=next(n for n in base.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_trace')
    use_cpu=next(k.value for n in ast.walk(prepare) if isinstance(n,ast.Call) and ast.unparse(n.func)=='prof.profile' for k in n.keywords if k.arg=='use_cpu')
    assert ast.unparse(use_cpu)=='ProfilerActivity.CPU in self.activities'
    evaluator=compile(ast.Expression(use_cpu),str(TORCH),'eval')
    assert eval(evaluator,dict(ProfilerActivity=types.SimpleNamespace(CPU='CPU'),self=types.SimpleNamespace(activities=['CUDA']))) is False
    helper_tree=ast.parse(HELPER.read_text());binder=next(n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='bind_generation_profile')
    call=next(n for n in ast.walk(binder) if isinstance(n,ast.Call) and ast.unparse(n.func)=='torch.profiler.profile')
    assert ast.unparse(call.keywords[0].value)=='[torch.profiler.ProfilerActivity.CUDA]'
    flags={k.arg:ast.literal_eval(k.value) for k in call.keywords if k.arg!='activities'}
    assert flags==dict(record_shapes=False,profile_memory=False,with_stack=False,with_flops=False)
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('item','cpu','to','clone','copy_','synchronize') for n in ast.walk(binder))
    old=ast.parse((H/'baseline32k-unsloth103-functional-to-sustained-PREP-v4.py').read_text())
    old_quant=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='quant_state_snapshot')
    new_quant=next(n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='quant_state_snapshot')
    # Metadata math and slot access are unchanged; only comments/string spacing differ.
    def code_ast(node):
        node=ast.parse(ast.unparse(node)).body[0];node.body=node.body[1:]
        for n in ast.walk(node):
            if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('Cached Python'):n.value='scope'
        return ast.dump(node,include_attributes=False)
    assert code_ast(old_quant)==code_ast(new_quant)
    cm_node=next(n for n in ast.walk(ast.parse(RL.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='unsloth_unwrap_model_for_generation')
    cm_code=compile(ast.fix_missing_locations(ast.Module(body=[cm_node],type_ignores=[])),str(RL),'exec',dont_inherit=True)
    cases=[];old_getfile=inspect.getfile
    try:
        with tempfile.TemporaryDirectory(prefix='cuda-observer6-cpu-') as directory:
            for case in ('eight_after_two','soft_stop','warmup_EOS','capture_EOS','start_error','constructor_error','stop_error','export_error','oversize','native_error','native_and_stop_error','native_CUDA','fatal_start_CUDA','fatal_stop_CUDA','fatal_timeout','quant_metadata_error','Tensor_clone','shape_metadata_error','cache_metadata_error','metadata_CUDA_error'):
                events=[];state={};clock=[0.0];native_calls=[];returned=object();tensor=Tensor();primary=RuntimeError('actual native fixture failure')
                if case=='native_CUDA':primary=RuntimeError('CUDA error: illegal memory access')
                fault=RuntimeError('CUDA error: invalid device function') if case in ('fatal_start_CUDA','fatal_stop_CUDA','metadata_CUDA_error') else TimeoutError('original bounded timeout')
                class Profiler:
                    def __init__(self,**kw):
                        assert kw==dict(activities=['CUDA'],**flags);events.append(('construct',len(native_calls)))
                        if case=='constructor_error':raise RuntimeError('observer constructor unavailable')
                    def start(self):
                        events.append(('start',len(native_calls)))
                        if case=='start_error':raise RuntimeError('observer start unavailable')
                        if case in ('fatal_start_CUDA','fatal_timeout'):raise fault
                    def stop(self):
                        events.append(('stop',len(native_calls)))
                        if case in ('stop_error','native_and_stop_error'):raise RuntimeError('observer stop unavailable')
                        if case=='fatal_stop_CUDA':raise fault
                    def export_chrome_trace(self,path):
                        events.append(('export',len(native_calls)))
                        if case=='export_error':raise OSError('observer export unavailable')
                        with open(path,'wb') as stream:
                            if case=='oversize':stream.truncate(16*2**20+1)
                            else:stream.write(b'{}')
                mocked=types.SimpleNamespace(Tensor=Tensor,is_grad_enabled=lambda:False,profiler=types.SimpleNamespace(profile=Profiler,ProfilerActivity=types.SimpleNamespace(CUDA='CUDA',CPU='CPU')))
                owner=type('Gemma4TextModel',(),{})();owner.gradient_checkpointing=True
                def original_forward(*args,**kwargs):
                    native_calls.append(len(native_calls)+1);clock[0]+=5.0 if case=='soft_stop' and len(native_calls)>2 else .01
                    if case in ('native_error','native_and_stop_error','native_CUDA') and len(native_calls)==4:raise primary
                    return returned
                owner.forward=original_forward
                model=types.SimpleNamespace(modules=lambda:[owner],named_modules=lambda:[],generate=None)
                if case=='quant_metadata_error':
                    bad=types.SimpleNamespace(_int4_quant_state=object());model.named_modules=lambda:[('bad',bad)]
                maximum=1 if case=='warmup_EOS' else 4 if case=='capture_EOS' else 20
                class Metadata:
                    @property
                    def shape(self):
                        if case=='metadata_CUDA_error':raise fault
                        raise RuntimeError('ordinary shape metadata unavailable')
                    @property
                    def layers(self):raise RuntimeError('ordinary cache metadata unavailable')
                def original_generate(*args,**kwargs):
                    for _ in range(maximum):
                        inputs=Metadata() if case in ('shape_metadata_error','metadata_CUDA_error') else types.SimpleNamespace(shape=(2,1))
                        cache=Metadata() if case=='cache_metadata_error' else None
                        assert owner.forward(input_ids=inputs,past_key_values=cache) is returned
                    return tensor if case=='Tensor_clone' else returned
                model.generate=original_generate
                inspect.getfile=lambda actual: str(TORCH) if actual is Profiler else old_getfile(actual)
                helper.time=types.SimpleNamespace(monotonic=lambda:clock[0],monotonic_ns=lambda:int(clock[0]*1e9))
                trace=Path(directory)/(case+'.json');restore=helper.bind_generation_profile(mocked,model,state,trace)
                observed_generate=model.generate
                @contextlib.contextmanager
                def unwrap_model_for_generation(actual,*args,**kwargs):yield actual
                mode_events=[]
                fast=types.SimpleNamespace(for_inference=lambda m:mode_events.append('inference'),for_training=lambda m,**kw:mode_events.append(('training',kw)))
                namespace=dict(contextmanager=contextlib.contextmanager,unwrap_model_for_generation=unwrap_model_for_generation,FastLanguageModel=fast,torch=mocked)
                exec(cm_code,namespace);cm=namespace['unsloth_unwrap_model_for_generation'];caught=None
                try:
                    with cm(model) as unwrapped:
                        temporary_outer=unwrapped.generate
                        value=unwrapped.generate()
                        assert unwrapped.generate is temporary_outer
                        if case=='Tensor_clone':assert value[0]=='native_clone' and value[1] is tensor and tensor.clones==1
                        else:assert value is returned
                        count_before=len(native_calls);value2=unwrapped.generate()
                        assert len(native_calls)==count_before+maximum and unwrapped.generate is temporary_outer
                        if case=='Tensor_clone':assert value2[0]=='native_clone' and tensor.clones==2
                        else:assert value2 is returned
                except BaseException as error:caught=error
                assert model.generate is observed_generate and mode_events[-1]==('training',{'use_gradient_checkpointing':True})
                restore();restore();s=state['generation_profile']
                assert model.generate is original_generate and owner.forward is original_forward and s['restored'] and s['inner_forward_restored']
                fatal=case in ('native_error','native_and_stop_error','native_CUDA','fatal_start_CUDA','fatal_stop_CUDA','fatal_timeout','metadata_CUDA_error')
                if fatal:assert caught is (primary if case.startswith('native') else fault)
                else:assert caught is None and len(native_calls)==2*maximum
                starts=[n for label,n in events if label=='start']
                if case=='constructor_error':assert not starts and s['capture_attempted']
                elif maximum>=3:assert starts==[2]
                else:assert not starts and not s['capture_attempted'] and s['profiling_status']=='UNKNOWN'
                if case in ('eight_after_two','Tensor_clone'):assert len(s['calls'])==8 and s['trace_accepted'] and s['profiling_status']=='PASS'
                if case=='soft_stop':assert len(s['calls'])==1 and s['calls'][0]['native_return_ordinal']==3 and s['trace_accepted']
                if case=='capture_EOS':assert len(s['calls'])==2 and s['trace_accepted']
                if case in ('start_error','constructor_error','stop_error','export_error','oversize','quant_metadata_error','shape_metadata_error','cache_metadata_error'):assert s['profiling_status']=='FAIL' and s['errors']
                if case in ('shape_metadata_error','cache_metadata_error'):
                    assert len(s['calls'])==8 and s['trace_accepted'] and all(set(r)=={'start_ns','end_ns','native_return_ordinal'} for r in s['calls'])
                    assert [r['native_return_ordinal'] for r in s['calls']]==list(range(3,11)) and len([e for e in s['errors'] if e['phase']=='forward_metadata'])==8
                if case=='metadata_CUDA_error':assert len(s['calls'])==1 and s['errors'][0]['phase']=='forward_metadata' and s['errors'][0]['fatal_CUDA_or_bound_error']
                if case=='oversize':assert trace.stat().st_size==16*2**20+1 and not s['trace_accepted']
                if case in ('stop_error','native_and_stop_error','fatal_stop_CUDA'):assert s['backend_cleanup_status']=='unknown_after_stop_error' and not s['profiler_stop_confirmed']
                if case in ('start_error','constructor_error'):assert not s['calls'] and s['disabled']
                cases.append(dict(case=case,passed=True,native_calls=len(native_calls),captured_calls=len(s['calls']),profile_status=s['profiling_status'],backend_cleanup_status=s['backend_cleanup_status'],trace_accepted=s['trace_accepted'],original_exception_identity_preserved=fatal,clone_context_and_terminal_restore=True,events=events))
    finally:inspect.getfile=old_getfile
    default=subprocess.run([sys.executable,'-B',str(HELPER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['GPU_framework_Docker_AP_calls']==0
    report=dict(schema=1,passed=True,helper=pin(HELPER),proof_source=pin(Path(__file__)),source_pins=[pin(TORCH),pin(RL),pin(H/'baseline32k-unsloth103-functional-to-sustained-PREP-v4.py'),pin(original_helper),pin(H/'baseline32k-unsloth103-functional-to-sustained-CPUproof-v5.json')],
        actual_Torch_CUDA_only_use_cpu_predicate=False,actual_RL_clone_context_executed=True,quant_slot_AST_unchanged=True,full_inverse_to_frozen5=True,metadata_only_routing_change=True,
        no_framework_GPU_payload_imports=True,source_identity_strict=True,flags=flags,cases=cases,wall_seconds=time.monotonic()-began,
        max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,CPU_ids=[44],cost=dict(max_seconds=30,max_RAM_bytes=1024*2**20,max_sparse_trace_bytes=16*2**20+1),
        qualification=dict(CPU_routing_lifecycle=True,actual_profiler_runtime=False,actual_GPU_capture=False,compiled_kernel_residency=False,training_quality=False,MFU=False,speedup=False),
        remaining_unknowns=['A harmless profiler.stop error preserves native calls but actual backend stop/activity remains unknown.','CUDA-only trace size and overhead require measured outcomes; no hard16MiB generation quota or MFU inferred.'])
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,cases=len(cases),helper_sha256=report['helper']['sha256'],output=str(OUT),wall_seconds=report['wall_seconds'])))
if __name__=='__main__':main()

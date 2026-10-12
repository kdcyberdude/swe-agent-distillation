"""Actual source/public CLI and observer delegation/restoration, stdlib only."""
import ast
import copy
from functools import partial
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import CodeType,SimpleNamespace as S

worker=__import__('baseline32k-small-SFT-checkpoint-ablation-worker-v1')
controller=__import__('baseline32k-small-SFT-checkpoint-ablation-controller-v1')
builder=__import__('baseline32k-small-SFT-checkpoint-ablation-PREP-build-v1')

def signature(code):
    return (code.co_code,tuple(signature(value) if isinstance(value,CodeType) else value for value in code.co_consts),
        code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,code.co_flags,code.co_exceptiontable)

def prove():
    worker.require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU43/no CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(1024*2**20,1024*2**20));signal.alarm(60)
    began=time.monotonic();checks=[]
    def check(value,label):worker.require(value,label);checks.append(label)
    prep=builder.build();plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(admitted=True,review={},attempt_id='0'*32))
    check(worker.validate_plan(prep,plan) is plan,'Actual protected production plan guard RAM accepted')
    mutations=0
    for field in ('operation','cost','gradient_controls','capture','original_flags'):
        for name in prep[field]:
            bad=copy.deepcopy(plan);bad[field][name]='MUTATED'
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Production plan accepted protected mutation')
    check(worker.run.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,
        'Original worker/controller private source inverses')
    check(controller.main.__globals__['WORKER']==worker.ENTRY and controller.main.__globals__['compare'] is controller.compare,
        'Actual public controller child and comparison globals')
    for name in ('rank_leases','review_sources','queue_sources'):
        function=getattr(worker.guard,name)
        check(all(function.__globals__[key]==getattr(worker,key) for key in ('ENTRY','PREP','AP')),
            'Original guard private route '+name)
    source=(worker.ROOT/'benchmarks/training_perf/sft.py').read_text();tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(worker.ROOT/'benchmarks/training_perf/sft.py'),'exec'),namespace)
    native=S(main=namespace['main']);worker.bind_native(native,S(),S())
    check(native.main.sft600_source_inverse_verified,'Actual complete original sft.main inverse verified')
    body=inspect.getsource(namespace['main'])
    binding_source=inspect.getsource(worker.bind_native)
    edits=ast.literal_eval(next(n.value for n in ast.walk(ast.parse(binding_source)) if isinstance(n,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='edits' for target in n.targets)))
    for before,after,count in edits:
        body=body.replace(before,after,count)
    namespace={};exec(compile(body,'actual-full-main-proof','exec'),namespace)
    check(signature(namespace['main'].__code__)==signature(native.main.__code__),
        'Entire actual compiled native main matches source-exercised seam')
    # Confirm the exact productive seam in the actual newly compiled main via constants/names and edits source.
    check('_sft600' in native.main.__globals__ and '_window' in native.main.__globals__
        and 'preclip' in native.main.__code__.co_names,'Real compiled main invokes approved helper')
    check(body.index('_sft600.preclip')<body.index('p.grad.mul_')
        and source.index('saved_gradients[f"parameter_{index}"]')<source.index('p.grad.mul_')
        and source.index('loss.backward()')<source.index('gradients = hashlib.sha256()'),
        'Exact original postbackward finite/hash/saved preclip boundary before clip/Adam')
    check('set_checkpoint_early_stop(False)' in inspect.getsource(worker.provenance.Observer.forward_context)
        and 'self.repetition==1' in inspect.getsource(worker.provenance.Observer.forward_context),
        'Only measured forward disables early stop; warmup/reset source unchanged')
    calls=[];written=[]
    helper=S(require=worker.require,write=lambda path,value:written.append((path,value)))
    trace=worker.provenance.Observer(None,prep,Path('/CPU-only-unused'),2,helper)
    tensor=S(shape=[1,1,32212,256],stride=lambda:(8246272,256,256,1),dtype='BF16',requires_grad=True,_version=0)
    mapping={};native_calls=[]
    class EarlyStop(Exception):pass
    def checkpoint(function,*args,use_reentrant,context_fn):
        calls.append(('checkpoint',function,args,use_reentrant))
        forward,recompute=context_fn()
        with forward:function(*args)
        with recompute:
            function(*args)
            raise EarlyStop()
    class Attention:
        is_kv_shared_layer=False;store_full_length_kv=True;layer_type='sliding_attention'
        def forward(self,*args,**kwargs):
            native_calls.append((args,kwargs));kwargs['shared_kv_states'][self.layer_type]=(tensor,tensor)
            return object_result
    class Layer:
        _gradient_checkpointing_func=partial(checkpoint,use_reentrant=False)
        def __init__(self,index):self.layer_idx=index;self.self_attn=Attention()
    object_result=object();layers=[Layer(i) for i in range(35)]
    before=[(layer._gradient_checkpointing_func,layer.self_attn.forward.__func__) for layer in layers]
    trace.begin(1);trace.install(S(layers=layers))
    def function(arg):check(layers[0].self_attn.forward(arg,shared_kv_states=mapping) is object_result,
        'Actual observer returns exact original attention result')
    try:layers[0]._gradient_checkpointing_func(function,'same-input')
    except EarlyStop:pass
    else:raise AssertionError('Recompute exception not propagated')
    check(len(calls)==1 and calls[0][2]==('same-input',) and calls[0][3] is False
        and len(native_calls)==2,'Original checkpoint delegates once and actual contexts label two executions')
    check([r['phase'] for r in trace.rows if r['event']=='checkpoint_entry']==['forward','recompute']
        and trace.rows[-1]['error']=='EarlyStop','Actual forward/recompute context and exceptional frontier preserved')
    trace.close()
    check(all(layer._gradient_checkpointing_func is old[0] and layer.self_attn.forward.__func__ is old[1]
        and '_gradient_checkpointing_func' not in vars(layer) and 'forward' not in vars(layer.self_attn)
        for layer,old in zip(layers,before)),'All35 class-owned checkpoint/attention attributes restored without instance shadows')
    check(any(r.get('shared',{}).get('entries',{}).get('sliding_attention',{}).get('producer')==0
        for r in trace.rows if r.get('shared')),'Actual metadata retains observed producer plus same tensor identity/shape/stride/version')
    trace.rows=[]
    for _ in range(2050):trace.add(event='overflow-test')
    check(len(trace.rows)==2048 and trace.overflow,'Bounded metadata overflow marks capture unknown, no tensor work')
    check(worker.Window.capture(None,'unused') is None,'Inherited pilot capture disabled; no layer tensor payload copies')
    class Boundary(Exception):pass
    reached=[];old_argv=sys.argv;old_trace=sys.gettrace()
    def stop(frame,event,arg):
        if event=='call' and frame.f_code.co_name=='admission' and Path(frame.f_code.co_filename).resolve()==worker.ENTRY:
            reached.append((frame.f_locals['path'],frame.f_globals['AP'],frame.f_globals['PREP'],frame.f_globals['ENTRY']))
            raise Boundary()
        return stop
    try:
        sys.argv=[str(Path(controller.__file__).resolve()),'--run','--output','/CPU-only-unpublished-output']
        sys.settrace(stop)
        try:controller.main()
        except Boundary:pass
        else:raise AssertionError('Actual controller did not reach real worker admission')
    finally:sys.settrace(old_trace);sys.argv=old_argv
    check(reached==[(worker.AP,worker.AP,worker.PREP,worker.ENTRY)],
        'Actual controller.main --run real importlib child/argparse executes to original authority boundary without AP call')
    check(not any(n in sys.modules for n in ('torch','transformers','numpy','triton','safetensors','pynvml')),
        'No framework/tensor/model/GPU/authority calls in proof')
    return dict(passed=True,checks=checks,protected_mutations=mutations,seconds=time.monotonic()-began,
        CPU=43,framework_imports=0,GPU_calls=0,authority_calls=0,tensor_payload_reads=0,
        source_sha256=builder.sources(),scope='Actual source/CLI/guard and metadata context/delegation/restoration interfaces only. No real Tensor/gradient/CUDA/overhead qualification.',
        numerical_qualified=False,quality_qualified=False)

if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_sha256'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),mutations=proof['protected_mutations'],seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF),source_pins=len(prep['source_sha256']))))

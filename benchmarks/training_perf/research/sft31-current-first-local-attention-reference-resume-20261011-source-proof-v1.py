"""CPU43 source and descriptor proof; no framework or actual operand reads."""
import ast
import builtins
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import textwrap
import time
from contextlib import redirect_stdout
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path); value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value); return value


class Tensor:
    ordinal = 10
    def __init__(self, shape, device='cuda:0'):
        Tensor.ordinal += 1; self.pointer=Tensor.ordinal; self.shape=tuple(shape)
        self.dtype='BF16'; self.device=device; self.is_sparse=False; self._version=0
    def data_ptr(self): return self.pointer
    def storage_offset(self): return 0
    def stride(self):
        result=[]; size=1
        for n in reversed(self.shape): result.append(size); size*=n
        return tuple(reversed(result))
    def numel(self): return math.prod(self.shape)
    def element_size(self): return 2
    def detach(self): return self
    def clone(self, **kwargs): return Tensor(self.shape,self.device)


def fake_torch():
    state=[False,False]
    class Event:
        def record(self,stream): pass
        def query(self): return True
    class Function:
        @classmethod
        def apply(cls,*args):
            ctx=SimpleNamespace(save_for_backward=lambda *x:setattr(ctx,'saved_tensors',x))
            out=cls.forward(ctx,*args); out.ctx=ctx; out.cls=cls; return out
    matmul=SimpleNamespace(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)
    t=SimpleNamespace(bfloat16='BF16',preserve_format='preserve',cuda=SimpleNamespace(Event=Event,current_stream=lambda d:'descriptor-stream'),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)),
        autograd=SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=lambda x:x)),
        are_deterministic_algorithms_enabled=lambda:state[0],is_deterministic_algorithms_warn_only_enabled=lambda:state[1])
    def setflags(enabled,*,warn_only=False): state[:]=[enabled,warn_only]
    t.use_deterministic_algorithms=setflags
    return t


class Registry(dict):
    def register(self,key,value): self[key]=value


def fixture(observer, installer, fail_vjp=False):
    t=fake_torch(); native=SimpleNamespace(NAME='native8',tiled_attention_forward=lambda *x:None,
        _ReleasedInputsBackward=SimpleNamespace(backward=lambda *x:None))
    class Mask:
        def __init__(self,length,window): self.length,self.window=length,window
    native.TrainingMask=Mask
    registry=Registry({native.NAME:native.tiled_attention_forward})
    def forward(q,k,v,w): return Tensor((1,1627,32,256))
    def vjp(q,k,v,g,w):
        if fail_vjp: raise RuntimeError('descriptor VJP primary')
        return Tensor(q.shape),Tensor(k.shape),Tensor(v.shape)
    core=SimpleNamespace(validate=lambda *x,**kw:None,forward=forward,vjp=vjp,ledger={})
    installer.candidate=SimpleNamespace(create=lambda torch,enabled:core)
    owner=installer.Owner(native,t,registry,5,'candidate',root_admitted=True); owner.start(); owner.step=1
    batch=dict(sha256='a'*64,global_target_tokens=417,per_rank=[{}]*4+[dict(instance_id='example4',input_tokens=1627,target_tokens=75),{}])
    example=dict(instance_id='example4',input_tokens=1627,target_tokens=75,original_example_index=4,rank=5,batch_index=0,
        policy_sha256='b'*64,unchanged_global_batch_sha256='a'*64)
    plan=dict(original_corpus=dict(batches=[batch]),hardware_aware_placement=dict(orders=[[0,1,2,3,5,4]],policy=dict(sha256='b'*64)))
    capture=observer.Capture('candidate',plan,Path('/source-descriptor/no-output'),example)
    runtime=SimpleNamespace(rank=5,device='cuda:0',done=False,completed_updates=0)
    policy=SimpleNamespace(config=SimpleNamespace(_attn_implementation=native.NAME),
        named_parameters=lambda:[(str(i),SimpleNamespace(requires_grad=True)) for i in range(220)])
    t.distributed=SimpleNamespace(barrier=lambda:None)
    original_import=builtins.__import__
    def imports(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='torch': return t
        if name=='torch.distributed': return t
        if name=='gemma_tiled_efficient_training_v8': return native
        if name=='transformers.modeling_utils': return SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry)
        return original_import(name,globals,locals,fromlist,level)
    builtins.__import__=imports
    try: capture.install(policy,runtime)
    finally: builtins.__import__=original_import
    for phase in ('forward','backward'):
        with capture.phase(phase): pass
    capture.marker(1,0,'a'*64,'c'*64,417)
    with capture.phase('forward'):
        registry[native.NAME](SimpleNamespace(layer_idx=0,sliding_window=1024,num_key_value_groups=2,is_causal=True),
            Tensor((1,32,1627,256)),Tensor((1,16,1627,256)),Tensor((1,16,1627,256)),native.TrainingMask(1627,1024),scaling=1.0)
    assert capture.bytes==0
    return capture,owner,t,native,registry


def scalar_derivative():
    """Tiny independent mathematical index/Jacobian control, not numerical promotion."""
    Q=[0.3,-0.2,0.7]; K=[0.8,-0.4,0.1]; V=[0.9,0.2,-0.5]; G=[0.4,-0.8,0.6]
    def output(q,k,v,window):
        total=0.0
        for i in range(3):
            keys=[j for j in range(3) if j<=i and (window is None or j>i-window)]
            logits=[q[i]*k[j] for j in keys]; maximum=max(logits); exp=[math.exp(x-maximum) for x in logits]
            P=[x/sum(exp) for x in exp]; total+=G[i]*sum(p*v[j] for p,j in zip(P,keys))
        return total
    worst=0.0
    for window in (None,1,2):
        gradients=[[0.0]*3 for _ in range(3)]
        for i in range(3):
            keys=[j for j in range(3) if j<=i and (window is None or j>i-window)]
            raw=[math.exp(Q[i]*K[j]) for j in keys]; P=[x/sum(raw) for x in raw]
            dP=[G[i]*V[j] for j in keys]; delta=sum(p*g for p,g in zip(P,dP))
            for p,j,g in zip(P,keys,dP):
                ds=p*(g-delta); gradients[0][i]+=ds*K[j]; gradients[1][j]+=ds*Q[i]; gradients[2][j]+=p*G[i]
        for slot in range(3):
            for i in range(3):
                high=[Q.copy(),K.copy(),V.copy()]; low=[Q.copy(),K.copy(),V.copy()]
                high[slot][i]+=1e-6; low[slot][i]-=1e-6
                observed=(output(*high,window)-output(*low,window))/2e-6
                worst=max(worst,abs(observed-gradients[slot][i]))
        assert gradients[0][0]==gradients[1][0] if window==1 else gradients[0][0]==0
    assert worst<1e-8
    return worst


def main():
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30)); signal.alarm(120); began=time.monotonic()
    reads=dict(bytes=0,opens=0,paths={})
    def read_audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)): return
        mode=args[1]
        if isinstance(mode,str) and any(c in mode for c in 'wax+'): return
        path=Path(os.fsdecode(args[0])).resolve()
        if not path.is_relative_to(ROOT): return
        if path.is_relative_to(ROOT/'benchmarks/results') or path.suffix in ('.safetensors','.bin','.pt','.so'):
            raise AssertionError('No actual artifact/model/library payload open')
        if not path.exists(): return
        size=path.stat().st_size
        assert size<=32*2**20 and reads['bytes']+size<=64*2**20, 'Source/compact metadata proof budget'
        reads['bytes']+=size; reads['opens']+=1; reads['paths'][str(path)]=reads['paths'].get(str(path),0)+1
    sys.addaudithook(read_audit)
    gates={}; negatives=[]
    observer=load(HERE/(PREFIX+'observer-v1.py'),'source_attention_capture')
    installer=load(HERE/'sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py','source_actual_centered_installer')
    worker=load(HERE/(PREFIX+'worker-v1.py'),'source_capture_worker')
    controller=load(HERE/(PREFIX+'controller-v1.py'),'source_capture_controller')
    assemble=load(HERE/(PREFIX+'assemble-v1.py'),'source_capture_assembly')
    prepare=load(HERE/(PREFIX+'prepare-v1.py'),'source_capture_constructor')
    prep=prepare.build()
    assert worker._inverse==worker._original and controller._inverse==controller._original
    gates['whole_worker_controller_source_inverses']=True
    assert assemble._inverse==assemble._original and assemble.PREFIX==PREFIX
    gates['whole_root_assembly_identity_decision_inverse']=True
    assert worker.ENTRY==HERE/(PREFIX+'worker-v1.py') and worker.PREP==HERE/(PREFIX+'preparation-v1.json')
    assert worker.PREFIX==controller.PREFIX==PREFIX and worker.COST['observer_clone_bytes_per_arm']==319881216
    gates['physical_provider_identity_and_cap']=True
    factories={}; old_rank=os.environ.get('LOCAL_RANK')
    try:
        for arm,rank in [('control',4),('candidate',5)]:
            os.environ['LOCAL_RANK']=str(rank)
            base=worker.provider(prep,arm)
            ref=prep['arms'][arm]['AP']; raw=Path(ref['path']).read_bytes()
            assert len(raw)==ref['bytes']<2*2**20 and hashlib.sha256(raw).hexdigest()==ref['sha256']
            earned=json.loads(raw); issued=dict(earned,numerical_capture=dict(contract=prep['capture_contract']))
            route=worker.build_route(arm,issued,earned,base,HERE/(PREFIX+'NO_ACTUAL_OUTPUT'),prep)
            source=Path(earned['selected_worker_snapshot']).read_text()
            tensor=route.namespace['training_source'](source,'candidate')
            assert hashlib.sha256(tensor.encode()).hexdigest()==prep['arms'][arm]['capture_tensor_sha256']
            assert route.numerical_capture.plan is issued and route.numerical_capture.selected
            assert route.namespace['__file__']==str(worker.ENTRY)
            assert route.namespace['queued_leases'].__globals__ is route.namespace
            hashes={}
            for name,target,original in [('raw_outer_source','globals_',inspect.getsource(route.route.worker.original.run)),
                ('route_main_source','namespace',inspect.getsource(route.route.worker.original.load_prior().main))]:
                rendered=route.namespace[name](original); compile(rendered,'actual_'+name,'exec')
                assert target+'.update(_numerical_capture=_numerical_capture)' in rendered
                if arm=='candidate': assert all(k in rendered for k in ('_placement_route','_gate_up_cache_marker','_gate_up_cache_terminal'))
                hashes[name]=hashlib.sha256(rendered.encode()).hexdigest()
            cref=prep['arms'][arm]['controller']; native_controller=controller.load(cref['path'],'retained_controller_'+arm)
            _,rendered=controller.compose(arm,issued,earned,native_controller,worker)
            assert 'attention.json' in rendered['controller'] and 'first-local.json' not in rendered['controller']
            compile(rendered['controller'],'actual_controller_'+arm,'exec')
            factories[arm]=dict(actual_tensor_sha256=hashlib.sha256(tensor.encode()).hexdigest(),
                original_tensor_sha256=prep['arms'][arm]['tensor_sha256'],compiler_sha256=hashes,
                same_endpoint_and_tensor_phase_export=True,current_worker_identity_and_real_lease_namespace=True)
    finally:
        if old_rank is None: os.environ.pop('LOCAL_RANK',None)
        else: os.environ['LOCAL_RANK']=old_rank
    gates['both_actual_factories_compilers_tensor_and_selected_controller']=True
    old='with storage, torch.profiler.record_function("SFT/forward"):\n    pass\nwith torch.profiler.record_function("SFT/backward"):\n    pass\n'
    phase=observer.phase_source(old); compile(phase,'phase_inverse','exec'); assert phase.count('_numerical_capture.phase')==2
    try: observer.phase_source(old.replace('SFT/backward','changed'))
    except ValueError: negatives.append('missing_phase_seam')
    else: raise AssertionError('Missing seam accepted')
    gates['two_source_phase_seams']=True
    gf=load(HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py','frozen_GF_source')
    rendered=gf.render(); assert gf.inverse(rendered)==gf._source('base'); compile(rendered,'actual_GF_body','exec')
    gates['actual_GF_whole_arithmetic_source_inverse']=True
    strict=load(HERE/'sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py','frozen_strict_instrument')
    body=(HERE/'sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py').read_text()
    cls=next(n for n in ast.parse(body).body if isinstance(n,ast.ClassDef) and n.name=='_ReplicaBackwardBody')
    node=cls.body[0]; original='\n'.join(body.splitlines()[node.lineno-3:node.end_lineno])+'\n'
    changed=strict.instrument(original); assert changed.replace(strict.AFTER,strict.BEFORE)==original
    gates['native_resident32_nested_flag_whole_arithmetic_inverse']=True
    capture,owner,t,native,registry=fixture(observer,installer)
    with capture.phase('backward'):
        for layer in (1,0):
            module=SimpleNamespace(layer_idx=layer,sliding_window=1024,num_key_value_groups=2,is_causal=True)
            result,_=registry[native.NAME](module,Tensor((1,32,1627,256)),Tensor((1,16,1627,256)),Tensor((1,16,1627,256)),native.TrainingMask(1627,1024),scaling=1.0)
            incoming=Tensor((1,1627,32,256)); gradients=result.cls.backward(result.ctx,incoming)
            assert len(gradients)==4 and gradients[-1] is None
    assert capture.completed=={0,1} and capture.bytes==observer.MAX_CLONE_BYTES and len(capture.records)==16
    assert capture.context is capture.phase_value is None and installer.flags(t)==[False]*5
    selected=capture.original; capture.restore(); assert registry[native.NAME] is selected
    owner.finish(False); assert registry[native.NAME] is native.tiled_attention_forward
    gates['actual_Centered_registry_forward_same_saved_VJP_and_success_restore']=True
    capture,owner,t,native,registry=fixture(observer,installer,fail_vjp=True)
    try:
        with capture.phase('backward'):
            module=SimpleNamespace(layer_idx=0,sliding_window=1024,num_key_value_groups=2,is_causal=True)
            out,_=registry[native.NAME](module,Tensor((1,32,1627,256)),Tensor((1,16,1627,256)),Tensor((1,16,1627,256)),native.TrainingMask(1627,1024),scaling=1.0)
            out.cls.backward(out.ctx,Tensor((1,1627,32,256)))
    except RuntimeError as e: assert str(e)=='descriptor VJP primary'
    else: raise AssertionError('Injected VJP did not fail')
    retained=dict(capture.values); owner.finish(False); capture.restore()
    assert capture.values==retained and len(retained)==5 and not capture.completed and installer.flags(t)==[False]*5
    gates['actual_owner_close_failure_then_callback_restore_retains_clones']=True
    def reject(name,callback):
        try: callback()
        except (ValueError,RuntimeError,KeyError,AssertionError): negatives.append(name)
        else: raise AssertionError(name+' accepted')
    reject('duplicate_marker',lambda:capture.marker(2,0,'a'*64,'c'*64,417))
    reject('modified_global_objective',lambda:capture.marker(1,0,'a'*64,'c'*64,418))
    reject('wrong_BF16_shape',lambda:capture.retain(1,'Q',Tensor((1,32,1626,256))))
    reject('duplicate_component',lambda:capture.retain(0,'Q',Tensor((1,32,1627,256))))
    reject('repeated_install',lambda:(capture.bind(owner),capture.bind(owner)))
    gates['capture_fail_closed_negatives']=True
    scalar_error=scalar_derivative(); gates['causal_local_scalar_common_forward_VJP_index_control']=True
    reference=(HERE/(PREFIX+'reference-v1.py')).read_text(); tree=ast.parse(reference)
    assert 'float64' not in reference and 'scaled_dot_product_attention' not in reference
    assert 'kp > qp - window' in reference and 'reversed(range(groups))' in reference and 'dS[:, 0].zero_()' in reference
    gates['FP32_reference_no_SDPA_hybrid_or_FP64']=True
    for p in HERE.glob(PREFIX+'*.py'): compile(p.read_bytes(),str(p),'exec')
    old_argv=sys.argv
    for suffix in ('worker-v1.py','controller-v1.py','assemble-v1.py','operation-v1.py'):
        path=HERE/(PREFIX+suffix); buffer=io.StringIO(); sys.argv=[str(path)]
        try:
            with redirect_stdout(buffer): exec(compile(path.read_bytes(),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
        finally: sys.argv=old_argv
        rows=buffer.getvalue().splitlines(); assert len(rows)==1 and json.loads(rows[0])['default_off'] is True
    gates['physical_default_off_main_exactly_once_no_framework']=True
    assert not any(n=='torch' or n.startswith('torch.') or n=='triton' for n in sys.modules)
    gates['all_owned_source_compile_framework_free']=True
    report=dict(schema='sft31_current_first_local_attention_source_proof_v1', source_review_passed=all(gates.values()),
        gates=gates, negatives=negatives, scalar_control_max_absolute_difference=scalar_error,
        current_GF_render_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
        actual_factories=factories,
        current_core_input_contract='new1627local Q32/KV16/D256,scale1/window1024; historical1924 inputs not reused',
        proof_scope='Actual Centered/registry/region/Owner.close callbacks with shape/storage descriptors. Arithmetic collaborators are not framework/model execution. Scalar Jacobian is a tiny mathematical index control only.',
        full_physical_admission_leases_Ready_earned=False, actual_tensor_arrays_read=0, framework_imports=0, GPU_calls=0,
        source_and_compact_metadata_read_budget=reads,
        qualifier=dict(numerical=False,fit=False,performance=False,training_quality=False),
        elapsed_seconds=time.monotonic()-began, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    target=HERE/(PREFIX+'source-proof-v1.json')
    with target.open('x') as handle: json.dump(report,handle,indent=2,allow_nan=False); handle.write('\n')
    print(json.dumps(dict(passed=report['source_review_passed'],gates=len(gates),negatives=len(negatives),elapsed_seconds=report['elapsed_seconds'])))
    signal.alarm(0)


if __name__=='__main__': main()

"""Real factories and call signatures with descriptors; no framework/payload."""
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-keysplit-resume-20261010-'


def check():
    assert sorted(os.sched_getaffinity(0)) == [46] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20)); signal.alarm(90)
    began = time.monotonic(); opened = 0
    def audit(event, args):
        nonlocal opened
        if event == 'import' and args[0].split('.')[0] in {'torch','numpy','transformers','safetensors'}:
            raise AssertionError('Framework import')
        if event == 'open' and isinstance(args[0], str) and Path(args[0]).exists():
            assert not args[0].endswith(('.safetensors', '.trace.json'))
            if args[1] is None or 'r' in args[1]:
                opened += Path(args[0]).stat().st_size; assert opened <= 32*2**20
    sys.addaudithook(audit); sys.path.insert(0, str(HERE)); checks={}
    def load(path, name):
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    worker=load(HERE/(PREFIX+'worker-v2.py'),'actual_held_keysplit_worker')
    candidate=load(HERE/(PREFIX+'candidate-v1.py'),'actual_keysplit_factory')
    assert worker.inverse==worker.original_run and len(worker.RUN_SEAMS)==17
    assert worker.run.__globals__['admission'] is worker.admission and worker.run.__globals__['private_backend'] is worker.backend
    inspect.signature(worker.admission).bind(Path('future_AP'),Path('future_output'),prepared_job={})
    assert worker.run.__globals__['verify_progress'] is worker.verify_progress
    assert all('-v2.json' in str(path) for path in (*worker.PREPS.values(),*worker.APS.values()))
    checks['actual_runner_inverse_and_new_callback_admission_namespace']=True
    low=(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/ATen/ops/_efficient_attention_backward_ops.h').read_text()
    assert 'int? num_splits_key=None' in low and 'Tensor logsumexp' in low and 'bool shared_storage_dqdkdv=False' in low
    checks['installed_low_level_schema_exposes_explicit_key_split']=True

    class Tensor:
        def __init__(self,shape,dtype='float32',strides=None):
            self.shape=tuple(shape);self.dtype=dtype;self.device='cuda:0'
            width=self.shape[-1];self._stride=strides or (self.shape[1]*self.shape[2]*width,self.shape[2]*width,width,1)
        def stride(self,index=None):return self._stride if index is None else self._stride[index]
        def transpose(self,a,b):
            shape=list(self.shape);shape[a],shape[b]=shape[b],shape[a];return Tensor(shape,self.dtype)
        def expand(self,*shape):return Tensor(shape,self.dtype,(0,0,self._stride[-2],1))
        def __getitem__(self,item):
            shape=list(self.shape)
            if item[0] is Ellipsis:
                shape[-1]=item[-1].stop;return Tensor(shape,self.dtype,self._stride)
            if item[0] is None:
                return Tensor((1,1,*self.shape),self.dtype,(0,0,self.shape[-1],1))
            selected=item[1];shape[1]=(selected.stop or shape[1])-(selected.start or 0)
            return Tensor(shape,self.dtype)
        def float(self):return Tensor(self.shape,'float32',self._stride)
        def to(self,dtype):return Tensor(self.shape,dtype,self._stride)
    class Positions:
        def __init__(self,length):self.length=length
        def __getitem__(self,item):return self
        def __le__(self,other):return Tensor((other.length,self.length),'bool',(self.length,1))
    class AttentionContext:
        def __enter__(self):pass
        def __exit__(self,*args):return False
    class Context:
        def save_for_backward(self,*values):self.saved_tensors=values
    class Function:
        @classmethod
        def apply(cls,*values):
            Function.last_cls=cls;Function.last_ctx=Context();return cls.forward(Function.last_ctx,*values)
    state={'flags':(True,False),'fail_op':None,'fail_restore':False,'calls':[]}
    def use(enabled,*,warn_only=False):
        if enabled and state['fail_restore']:raise OSError('synthetic_restore')
        state['flags']=(enabled,warn_only)
    def forward(query,key,value,bias,compute_logsumexp,dropout_p=0.0,is_causal=False,*,scale=None):
        assert compute_logsumexp is True and dropout_p==0 and is_causal is False and scale==1.0
        assert bias.shape==(1,32,1024,1924) and bias.stride(-2)==1928
        state['calls'].append(('forward',query,key,value,bias))
        return Tensor(query.shape),Tensor((1,32,1024,1)),Tensor((1,1,1,1)),Tensor((1,1,1,1))
    def backward(grad_out_,query,key,value,bias,out,cu_q,cu_k,max_q,max_k,lse,dropout,seed,offset,mask_type,bias_grad,*,scale=None,num_splits_key=None,window_size=None,shared_storage_dqdkdv=False):
        assert state['flags']==(False,False) and cu_q is cu_k is None
        assert query.shape==(1,1024,32,512) and grad_out_.shape==out.shape==query.shape
        assert key.shape==(1,1924,32,512) and max_q==1024 and max_k==1924
        assert mask_type==0 and bias_grad is False and dropout==0 and scale==1.0
        assert window_size is None and shared_storage_dqdkdv is False and num_splits_key in (2,4,8)
        state['calls'].append(('backward',num_splits_key))
        if state['fail_op'] is not None:raise state['fail_op']
        return Tensor(query.shape),Tensor(key.shape),Tensor(value.shape),None
    fake=SimpleNamespace(float32='float32',bool='bool',autograd=SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=lambda f:f)),
        are_deterministic_algorithms_enabled=lambda:state['flags'][0],is_deterministic_algorithms_warn_only_enabled=lambda:state['flags'][1],
        use_deterministic_algorithms=use,where=lambda allowed,*_:Tensor(allowed.shape),scalar_tensor=lambda *a,**k:object(),
        nn=SimpleNamespace(functional=SimpleNamespace(pad=lambda value,pad:Tensor((*value.shape[:-1],value.shape[-1]+pad[1])))),
        ops=SimpleNamespace(aten=SimpleNamespace(_scaled_dot_product_efficient_attention=SimpleNamespace(default=forward),_efficient_attention_backward=SimpleNamespace(default=backward))))
    resident_source=worker.RESIDENT.read_text();tree=ast.parse(resident_source)
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_ReplicaBackwardBody')
    scope={'torch':fake,'once_differentiable':lambda f:f};exec(compile(ast.Module(body=[node],type_ignores=[]),str(worker.RESIDENT),'exec'),scope)
    attend_tree=ast.parse((ROOT/'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v4.py').read_text())
    attend=next(n for n in attend_tree.body if isinstance(n,ast.FunctionDef) and n.name=='_attend')
    fake.arange=lambda start,end,**kwargs:Positions(end-start)
    fake.cat=lambda pieces,dim:pieces[0] if dim==1 and len(pieces)==1 else (_ for _ in ()).throw(AssertionError('One actual R32 piece'))
    attend_ns={'torch':fake,'prior':SimpleNamespace(KV_HEAD_CHUNK=32),'QUERY_HEAD_CHUNK':32,
               'repeat_kv':lambda value,groups:Tensor((value.shape[0],value.shape[1]*groups,*value.shape[2:]),value.dtype),
               'sdpa_kernel':lambda **kwargs:AttentionContext(),'SDPBackend':SimpleNamespace(EFFICIENT_ATTENTION='efficient')};exec(compile(ast.Module(body=[attend],type_ignores=[]),'actual_native_attend','exec'),attend_ns)
    def outer_forward(*args):return None
    resident=SimpleNamespace(kernel=SimpleNamespace(_attend=attend_ns['_attend']),_ReleasedInputsBackward=scope['_ReplicaBackwardBody'],tiled_attention_forward=outer_forward)
    for split in (2,4,8):
        actual=candidate.create(resident,split,fake)
        assert actual.tiled_attention_forward.__code__ is resident.tiled_attention_forward.__code__
        assert actual.kernel._attend.__code__ is resident.kernel._attend.__code__
        assert actual._ReleasedInputsBackward.backward.__code__ is resident._ReleasedInputsBackward.backward.__code__
        assert actual._ReleasedInputsBackward.backward.__globals__['kernel'] is actual.kernel
        output=actual.kernel._attend(Tensor((1,32,1024,512)),Tensor((1,8,1924,512)),Tensor((1,8,1924,512)),0,0,None,1.0)
        returned=Function.last_cls.backward(Function.last_ctx,output)
        assert returned[0].shape==(1,32,1024,512) and returned[1].shape==(1,32,1924,512)
        assert state['flags']==(True,False) and actual._keysplit_stats['deterministic_flags_restored']==1
        checks['real_factory_forward_back_schema_and_restore_split'+str(split)]=True
    assert actual.kernel._attend.__globals__['prior'] is attend_ns['prior']
    checks['actual_cloned_production_attend_intercepts_SDPA_with_prior_alias']=True
    for operations in (1,2):
        count=2*operations
        guard_scope=SimpleNamespace(counts=dict(warmup=2,productive=0 if operations==1 else 2),region_returns=count,
            backward_calls=operations,backward_returns=operations,secondary_errors=[],active=False)
        ledger=dict(requested_key_splits=8,common_forward_calls=count,backward_calls=count,
                    deterministic_flags_restored=count,secondary_errors=[])
        bound=SimpleNamespace(_keysplit_stats=ledger)
        worker.verify_progress(bound,8,guard_scope,operations,2,fake,lambda torch:[False]*5)
        for key in ('common_forward_calls','backward_calls','deterministic_flags_restored'):
            ledger[key]=0
            try:worker.verify_progress(bound,8,guard_scope,operations,2,fake,lambda torch:[False]*5)
            except ValueError:pass
            else:raise AssertionError('Missed bound alias accepted')
            ledger[key]=count
        ledger['secondary_errors']=[dict(type='synthetic')]
        try:worker.verify_progress(bound,8,guard_scope,operations,2,fake,lambda torch:[False]*5)
        except ValueError:pass
        else:raise AssertionError('Secondary failure accepted')
        ledger['secondary_errors']=[]
        try:worker.verify_progress(bound,8,guard_scope,operations,2,fake,lambda torch:[True,False,False,False,False])
        except ValueError:pass
        else:raise AssertionError('Escaped flags accepted')
    checks['actual_runtime_guard_rejects_missing_alias_secondary_and_escaped_flags']=True
    original=ValueError('synthetic_operation_primary');state['fail_op']=original
    try:Function.last_cls.backward(Function.last_ctx,output)
    except ValueError as error:assert error is original and state['flags']==(True,False)
    else:raise AssertionError('Primary lost')
    checks['actual_operation_failure_restores_determinism']=True
    state['fail_restore']=True
    try:Function.last_cls.backward(Function.last_ctx,output)
    except ValueError as error:assert error is original
    else:raise AssertionError('Cleanup masked primary')
    assert actual._keysplit_stats['secondary_errors'][-1]['type']=='OSError'
    checks['actual_primary_plus_restore_failure_preserves_primary']=True
    state['fail_op']=None;state['flags']=(True,False)
    try:Function.last_cls.backward(Function.last_ctx,output)
    except OSError:pass
    else:raise AssertionError('Cleanup-only failure accepted')
    checks['cleanup_only_failure_rejects']=True
    assert resident._ReleasedInputsBackward.backward is scope['_ReplicaBackwardBody'].backward
    checks['private_classes_and_function_globals_leave_native_unmodified']=True
    assert not any(name.split('.')[0] in {'torch','numpy','transformers','safetensors'} for name in sys.modules)
    signal.alarm(0)
    return dict(schema='native_stock_keysplit_source_descriptor_proof_v2',passed=all(checks.values()),checks=checks,
                CPU_seconds=time.monotonic()-began,source_metadata_open_bytes=opened,
                descriptor_stubs_not_actual_Torch_or_numeric_proof=True,actual_AP_admission=False,
                actual_fixture_reference_trace_reads=0,GPU_calls=0,qualification={k:False for k in ('numerical','pilot','performance','broader_quality','sustained','hardware_limit')})


if __name__=='__main__':
    if '--check' not in sys.argv:print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        result=check()
        with (HERE/(PREFIX+'proof-v2.json')).open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
        print(json.dumps(dict(passed=result['passed'],checks=len(result['checks']),CPU_seconds=result['CPU_seconds'])))

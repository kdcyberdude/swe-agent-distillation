"""Execute the actual run restoration boundary and original restore body, scalar-only."""
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import CodeType,FunctionType,SimpleNamespace as S

worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
controller=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v2')
builder=__import__('baseline32k-small-sft-window32k-diagnostic-PREP-build-v2')


def signature(code):
    return (code.co_code,tuple(signature(v) if isinstance(v,CodeType) else v for v in code.co_consts),
        code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,code.co_argcount,
        code.co_posonlyargcount,code.co_kwonlyargcount,code.co_flags,code.co_exceptiontable)


def run_source(module):
    original=inspect.getsource(module.old.old.run);source=original
    for before,after in module.edits:
        worker.require(source.count(before)==1,'Actual unique full run seam')
        source=source.replace(before,after,1)
    return source


def boundary(source):
    """Literal real run assignments from metadata lookup to immediately before mask creation."""
    tree=ast.parse(source);function=tree.body[0]
    block=next(n for n in function.body if isinstance(n,ast.Try)).body
    start=next(i for i,n in enumerate(block) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='meta' for t in n.targets))
    end=next(i for i,n in enumerate(block) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets))
    nodes=copy.deepcopy(block[start:end])
    # The real run deletes its loaded CPU map immediately before source mask construction.
    worker.require(isinstance(nodes[-1],ast.Delete),'Actual no-extra-work pre-mask frontier')
    function=ast.FunctionDef(name='actual_restore_boundary',args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg=n) for n in ('torch','cpu','plan')],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=nodes+[ast.Return(value=ast.Tuple(elts=[ast.Name(id=n,ctx=ast.Load())
            for n in ('q','k','v','incoming')],ctx=ast.Load()))],decorator_list=[])
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope=dict(restore=worker.restore,dense_incoming_stride=worker.dense_incoming_stride)
    exec(compile(tree,'actual-run-metadata-restoration-boundary','exec'),scope)
    return scope['actual_restore_boundary']


def prove():
    worker.require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU43/no CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
    began=time.monotonic();checks=[]
    def check(value,label):worker.require(value,label);checks.append(label)
    prep=builder.build();meta=prep['fixture_metadata'];headers=prep['fixture_header']
    check('strides' not in meta and 'original_strides' in meta and 'original_incoming_stride' in meta,
        'Real failed-pilot metadata keys, unchanged rather than renamed proof data')
    check(meta==worker.read(prep['fixture_manifest']['path']),'Real metadata bytes/hash joined by builder')
    old_source=run_source(worker.prior);new_source=run_source(worker)
    check(old_source.count("meta['strides']")==1 and new_source==old_source.replace(
        "meta['strides']","meta['original_strides']",1),'Only one actual run source-key change')
    for module,source in ((worker.prior,old_source),(worker,new_source)):
        namespace=dict(module.run.__globals__);exec(compile(source,'full-source-proof','exec'),namespace)
        check(signature(namespace['run'].__code__)==signature(module.run.__code__),
            'Entire source proof matches actual published run code '+module.ENTRY.name)
    namespace=dict(worker.run.__globals__);exec(compile(new_source.replace(
        "meta['original_strides']","meta['strides']",1),'full-inverse-proof','exec'),namespace)
    check(signature(namespace['run'].__code__)==signature(worker.prior.run.__code__),
        'Entire actual v2 run inverse equals frozen v1, including nested generator and cleanup')
    calls=[];dtype=object()
    cpu={name:S(name=name,dtype=dtype,shape=row['shape']) for name,row in headers.items()}
    def empty_strided(shape,stride,**kwargs):
        check(kwargs==dict(dtype=dtype,device='cuda:0'),'Original restore allocation arguments '+str(len(calls)))
        record=dict(shape=list(shape),stride=list(stride),copy=None);calls.append(record)
        def copy_(value):record['copy']=value
        return S(copy_=copy_,stride=lambda:tuple(record['stride']))
    torch_interface=S(bfloat16=dtype,empty_strided=empty_strided)
    # Calls below enter the original restore function body; no substituted helper or framework module.
    check(worker.restore is worker.prior.restore and worker.restore.__code__ is worker.old.restore.__code__,
        'Actual original restore body, including shape and post-copy stride guards')
    try:boundary(old_source)(torch_interface,cpu,prep)
    except KeyError as error:check(error.args==('strides',) and not calls,'Actual v1 restoration boundary reproduces first KeyError before allocation')
    else:raise AssertionError('Frozen v1 missing-key failure not reproduced')
    restored=boundary(new_source)(torch_interface,cpu,prep)
    check(len(restored)==len(calls)==4,'Actual v2 run boundary restores Q/K/V/incoming once before mask or operation')
    for name,row in zip(('query','key','value','upstream_gradient'),calls):
        expected=meta['original_incoming_stride'] if name=='upstream_gradient' else meta['original_strides'][name]
        check(row==dict(shape=headers[name]['shape'],stride=expected,copy=cpu[name]),
            'Actual current shape/stride and original CPU object copy '+name)
    check('operation.native_mask(torch,q.device)' in new_source and
        new_source.index('operation.native_mask')>new_source.index('incoming=restore'),
        'Real source mask/math remains after successfully exercised restoration frontier')
    for name in ('admission','queue_sources','identity_gate'):
        function=getattr(worker,name)
        check(function.__code__ is getattr(worker.old.old,name).__code__ and
            all(function.__globals__[key]==getattr(worker,key) for key in ('AP','PREP','ENTRY')),
            'Original seven-FD '+name+' routes exact new paths')
    check(worker.main.__globals__['run'] is worker.run and worker.main.__globals__['AP']==worker.AP,
        'Actual public main calls v2 run/admission namespace')
    check(controller.main.__code__ is controller.prior.main.__code__ and
        controller.main.__globals__['worker'] is worker and controller.main.__globals__['WORKER']==worker.ENTRY
        and controller.main.__globals__['root_identity'] is controller.root_identity
        and controller.root_identity.__globals__['worker'] is worker,'Exact original controller body and new child/root identity route')
    class AdmissionBoundary(Exception):pass
    admission_calls=[]
    def stop_before_authority(path):
        admission_calls.append(path);raise AdmissionBoundary()
    previous_argv=sys.argv;previous_admission=worker.admission
    try:
        sys.argv=[str(Path(controller.__file__).resolve()),'--run','--output',
            str(worker.HERE/'unpublished-CPUproof-v2-output')]
        worker.admission=stop_before_authority
        try:controller.main()
        except AdmissionBoundary:pass
        else:raise AssertionError('Actual public controller did not reach admission boundary')
    finally:
        sys.argv=previous_argv;worker.admission=previous_admission
    check(admission_calls==[worker.AP],
        'Actual controller.main --run parser executes real stdlib/options to new AP boundary, no authority or output creation')
    check(worker.operation is worker.prior.operation and worker.EXECUTION is worker.prior.EXECUTION
        and worker.validate_plan is worker.prior.validate_plan,'Frozen operation, flags, resource limits and original plan guard unchanged')
    plan=dict(prep,default_off=False,dispatch_allowed=True,root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual public protected plan guard, RAM-only accepted current metadata')
    mutations=0
    for field in ('fixture_metadata','fixture_header','execution','cost','policy','startup_retry'):
        bad=copy.deepcopy(plan);bad[field]['CPU_PROOF_MUTATION']=True
        try:worker.validate_plan(prep,bad)
        except ValueError:mutations+=1
        else:raise AssertionError('Actual protected plan mutation accepted')
    check(not any(n in sys.modules for n in ('torch','numpy','transformers','triton','safetensors','pynvml')),
        'No framework/GPU/tensor-payload/authority import or call')
    return dict(schema='current32K_restore_metadata_boundary_CPUproof_v2',passed=True,checks=checks,
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=43,framework_imports=0,GPU_calls=0,
        tensor_payload_bytes_read=0,actual_AP_or_dispatch=False,source_sha256=builder.sources(),
        actual_runtime_metadata_keys_and_original_restore_body_exercised=True,
        scalar_interface_scope='Actual run AST assignments and original restore body; shape/stride/allocation/copy interfaces only, no tensor values or CUDA.',
        original_full_run_inverse_verified=True,source_mask_and_operation_not_executed=True,
        CUDA_ABI_or_tensor_math_checked=False,numerical_or_quality_qualified=False)


if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_proof'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),mutations=proof['protected_mutations'],
        seconds=proof['seconds'],PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF),
        source_pins=len(prep['source_sha256']))))

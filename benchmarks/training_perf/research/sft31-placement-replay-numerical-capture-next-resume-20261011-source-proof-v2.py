"""Actual decorated source-origin guard and reused unchanged source controls."""
from __future__ import annotations
import ast
import functools
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-numerical-capture-next-resume-20261011-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def origin_controls(old,new):
    installed=HERE.parents[1]/'.venv/lib/python3.12/site-packages/torch'
    collective=installed/'distributed/fsdp/_fully_shard/_fsdp_collectives.py'
    caller_path=installed/'distributed/fsdp/_fully_shard/_fsdp_param_group.py'
    decorator_path=installed/'utils/_contextlib.py'
    native_nodes=ast.parse(collective.read_text())
    native_node=next(n for n in native_nodes.body if isinstance(n,ast.FunctionDef) and n.name=='foreach_reduce')
    native_node.decorator_list=[]
    scope={}
    exec(compile(ast.Module(body=[native_node],type_ignores=[]),str(collective),'exec',flags=__import__('__future__').annotations.compiler_flag),scope)
    native=scope['foreach_reduce']
    decorate_scope={'functools':functools,'wrapper_origin_only':True}
    exec(compile('def decorate(function):\n @functools.wraps(function)\n def wrapped(*args, **kwargs):\n  return function(*args, **kwargs)\n return wrapped\n',str(decorator_path),'exec'),decorate_scope)
    decorated=decorate_scope['decorate'](native)
    assert inspect.getsourcefile(decorated)==str(decorator_path)
    assert inspect.getsourcefile(inspect.unwrap(decorated))==str(collective)
    assert inspect.unwrap(decorated).__globals__ is scope and decorated.__globals__ is decorate_scope
    caller=NS(foreach_reduce=decorated,__file__=str(caller_path))
    def actual_guard(component):
        tree=ast.parse(Path(component.__file__).read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Capture')
        install=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='install')
        selected=[]
        for node in install.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):continue
            selected.append(node)
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='require':break
        namespace={**vars(component),'caller':caller}
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(component.__file__)+':actual_install_origin_guard','exec'),namespace)
        return namespace['source_path']
    try:actual_guard(old)
    except ValueError as error:
        assert str(error)=='Exact installed native reduction and caller'
    else:raise AssertionError('Frozen V1 must reject the decorator file identity')
    assert actual_guard(new)==collective
    return dict(V1_error='Exact installed native reduction and caller',
        wrapper_source_path=str(decorator_path),unwrapped_native_source_path=str(collective),
        actual_pinned_native_SHA=new.COLLECTIVES_SHA,actual_pinned_caller_SHA=new.PARAM_GROUP_SHA,
        real_framework_imported=False,native_reduction_called=False)

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(name)=='1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/sft31-numerical-capture-V2-no-bytecode'
    began=time.monotonic();read_bytes=0
    def audit(event,args):
        nonlocal read_bytes
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));mode=args[1]
            if isinstance(mode,str) and not any(v in mode for v in ('w','a','x','+')) and path.is_file():
                assert path.suffix not in ('.so','.safetensors','.bin')
                size=path.stat().st_size;assert size<=16*2**20 and read_bytes+size<=32*2**20;read_bytes+=size
    sys.addaudithook(audit)
    proof_path=HERE/(PREFIX+'source-proof-v1.py')
    assert hashlib.sha256(proof_path.read_bytes()).hexdigest()=='4236677f637c50c7a1ff3ff03370f38c8a54675ae481f0cca3a7abce9fbc0a27'
    previous=load(proof_path,'unchanged_numerical_capture_source_controls')
    worker=load(HERE/(PREFIX+'worker-v2.py'),'actual_numerical_capture_V2')
    component=load(HERE/(PREFIX+'capture-v2.py'),'actual_native_capture_V2')
    old_component=load(HERE/(PREFIX+'capture-v1.py'),'held_native_capture_V1')
    before='source_path = Path(inspect.getsourcefile(native)).resolve()'
    after='source_path = Path(inspect.getsourcefile(inspect.unwrap(native))).resolve()'
    assert Path(component.__file__).read_text().replace(after,before,1)==Path(old_component.__file__).read_text()
    old_worker=(HERE/(PREFIX+'worker-v1.py')).read_text();inverse=Path(worker.__file__).read_text()
    for before,after in [('preparation-v1.json','preparation-v2.json'),("'-v1.json'","'-v2.json'"),('capture-v1.py','capture-v2.py')]:
        assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
    assert inverse==old_worker
    origin=origin_controls(old_component,component)
    prep=json.loads((HERE/(PREFIX+'preparation-v2.json')).read_text())
    saved_argv=sys.argv
    try:
        source=Path(worker.__file__).read_text();sys.argv=[str(worker.ENTRY)]
        exec(compile(source,str(worker.ENTRY),'exec'),{'__name__':'__main__','__file__':str(worker.ENTRY)})
        sys.argv=[str(worker.ENTRY),'--run','--plan','/wrong/absent.json','--mode','candidate','--output','/wrong/absent']
        previous.rejected(lambda:exec(compile(source,str(worker.ENTRY),'exec'),{'__name__':'__main__','__file__':str(worker.ENTRY)}))
    finally:sys.argv=saved_argv
    saved_rank=os.environ.get('LOCAL_RANK');os.environ['LOCAL_RANK']='0'
    try:tensors=previous.factory_controls(worker,prep)
    finally:
        if saved_rank is None:os.environ.pop('LOCAL_RANK',None)
        else:os.environ['LOCAL_RANK']=saved_rank
    capture_negatives=previous.capture_controls(component)
    assert not any(name in sys.modules for name in ('torch','numpy','triton','safetensors'))
    result=dict(schema='sft31_numerical_capture_source_origin_proof_v2',passed=True,
        source_review_scope='Actual decorated callable and exact install hash-guard prefix; reused unchanged two source factories, endpoint/account and tiny RAM clone/export/retirement controls',
        CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_bytes=read_bytes,
        origin=origin,capture_tensor_sha256=tensors,negative_controls=4+capture_negatives,
        gates=dict(whole_capture_single_origin_inverse=True,whole_worker_identity_inverse=True,
            decorated_V1_guard_rejects=True,decorated_V2_guard_accepts_actual_SHA=True,
            unwrap_globals_retained=True,physical_default_off=True,physical_wrong_AP_rejects_before_provider=True,
            both_factories_compiler_maps_and_Adam1_endpoint=True,unchanged_clone_export_retention_controls=True,
            no_framework_GPU_payload=True),
        qualification=worker.QUALIFICATION,actual_root_admission=False,actual_capture=False,
        holds=prep['holds'])
    target=HERE/(PREFIX+'source-proof-v2.json');assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':True,'gates':len(result['gates']),'source_metadata_bytes':read_bytes,'seconds':result['seconds']}))

if __name__=='__main__':main()

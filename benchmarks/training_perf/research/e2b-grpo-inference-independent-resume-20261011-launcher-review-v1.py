"""Source-only independent frozen launcher check; never passes --run."""
import argparse,builtins,contextlib,hashlib,importlib.util,io,json,os,random,resource,signal,sys,time
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
H=Path(__file__).resolve().parent
P='e2b-grpo-inference-independent-resume-20261011-'
LAUNCH=H/'e2b-grpo-inference-root-launch-resume-20261011-v1.py'
WORKER=H/'e2b-grpo-inference-megakernel-resume-20261011-operation-worker-v1.py'
OUT=H/(P+'launcher-review-v1.json');MD=H/(P+'launcher-review-v1.md')
def pin(path):
    data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def main():
    started=time.monotonic()
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True
    argparse.ArgumentParser()
    count=[0]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','vllm','transformers','safetensors')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if write:assert path in (OUT,MD),'Only owned proof outputs may be written';return
        assert path in (LAUNCH,WORKER,H/(P+'source-review-v1.json'),Path(__file__).resolve()),'No operation/artifact reads'
        assert path.stat().st_size<=1<<20
        count[0]+=path.stat().st_size;assert count[0]<=32<<20
    sys.addaudithook(audit)
    launcher=pin(LAUNCH);worker=pin(WORKER);previous_review=pin(H/(P+'source-review-v1.json'))
    assert (launcher['bytes'],launcher['sha256'])==(568,'6edca474c9019a80e43e483a1e3515dd4f29a3f6f6737323e50efdbca930c4a2')
    assert (worker['bytes'],worker['sha256'])==(7134,'1db517ea1018bdc37c64e9506aae0ccb9ba36db369626f10f61cf494e74c0aab')
    assert previous_review['sha256']=='5bd8c06da28ac36a3c8b892426a2e7f8ab6fef3fa782c1165bb86747db4e9e53'
    assert not LAUNCH.stat().st_mode&0o222 and not WORKER.stat().st_mode&0o222
    source=LAUNCH.read_bytes();saved_argv=sys.argv;saved_math=os.environ.get('NUMEXPR_NUM_THREADS')
    seen=[]
    def entered(program,namespace):
        seen.append(dict(file=namespace['__file__'],name=namespace['__name__'],argv=list(sys.argv),NUMEXPR=os.environ.get('NUMEXPR_NUM_THREADS')))
        return builtins.exec(program,namespace)
    try:
        sys.argv=[str(LAUNCH)];os.environ.pop('NUMEXPR_NUM_THREADS',None)
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            builtins.exec(compile(source,str(LAUNCH),'exec'),dict(__file__=str(LAUNCH),__name__='__main__',__builtins__={**vars(builtins),'exec':entered}))
        assert len(seen)==1 and seen[0]==dict(file=str(WORKER),name='__main__',argv=[str(LAUNCH)],NUMEXPR='1')
        assert 'HELD default-off' in stream.getvalue()
        assert not any(k in sys.modules for k in ('torch','vllm','numpy','triton','safetensors'))
        # Exact frozen launcher with only a RAM-backed worker read containing a stale byte.
        class RAMPath:
            def __init__(self,value):self.value=value
            def with_name(self,name):assert name==WORKER.name;return self
            def read_bytes(self):return WORKER.read_bytes()+b' '
        def imports(name,*args,**kwargs):
            if name=='pathlib':return SimpleNamespace(Path=RAMPath)
            return builtins.__import__(name,*args,**kwargs)
        seen.clear();os.environ['NUMEXPR_NUM_THREADS']='stale_control'
        try:
            builtins.exec(compile(source,str(LAUNCH),'exec'),dict(__file__=str(LAUNCH),__name__='__main__',__builtins__={**vars(builtins),'exec':entered,'__import__':imports}))
        except ValueError as error:assert str(error)=='Frozen operation worker changed'
        else:raise AssertionError('Stale worker was executed')
        assert not seen and os.environ['NUMEXPR_NUM_THREADS']=='stale_control'
    finally:
        sys.argv=saved_argv
        if saved_math is None:os.environ.pop('NUMEXPR_NUM_THREADS',None)
        else:os.environ['NUMEXPR_NUM_THREADS']=saved_math
        signal.alarm(0)
    gates=dict(exact_frozen_launcher_worker_and_prior_review=True,SHA_verified_before_environment_or_worker_execution=True,NUMEXPR_one_before_native_entry=True,original_worker_file_and_native_main_unchanged=True,CLI_argv_preserved_and_defaultoff_framework_free=True,stale_worker_rejected_before_entry=True)
    result=dict(schema='independent_e2b_operation_root_launcher_source_review_v1',source_review_passed=True,gates=gates,blockers=[],launcher=launcher,worker=worker,operation_source_review=previous_review,proof=pin(Path(__file__)),scope='Actual physical frozen launcher default-off execution and RAM-backed stale worker negative. No --run, admitted plan, GPU, framework, queue or operation invocation.',queue_limitation_resolution='Pinned launcher supplies NUMEXPR_NUM_THREADS=1 before exact native V1 entry; root must pin it in the queue manifest and retain all operation plan/device/lease/resource gates.',actual_operation_invocations=0,framework_imports=0,actual_artifact_or_payload_bytes=0,quality_qualified=False,performance_qualified=False,created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=1<<30,wall_hard_seconds=120,source_metadata_bytes=count[0],wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    assert not OUT.exists() and not MD.exists()
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    MD.write_text('Pinned root launcher source review PASS: 6 gates, no blockers.\n\nThe physical default-off launcher checks the exact V1 worker SHA before changing the environment or executing the worker, supplies NUMEXPR_NUM_THREADS=1, preserves the original worker __file__ and CLI arguments, and reaches its unchanged held path without framework imports. A stale-byte worker fixture rejects before environment mutation or entry.\n\nThis resolves the source-level queue environment mismatch. Root must pin the launcher in its manifest and earn the real plan, package/device identity, exclusive lease and resource gates. No operation, GPU, numerical, timing, actor or quality result was earned.\n')
    for path in (OUT,MD,Path(__file__)):path.chmod(0o444)
    print(json.dumps(dict(source_review_passed=True,gates=len(gates),pins=[pin(x) for x in (OUT,MD,Path(__file__))],resources=result['resources'])))
if __name__=='__main__':main()

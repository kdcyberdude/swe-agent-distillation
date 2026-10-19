"""Primary-admitted CPU-only nvcc. Does not initialize CUDA or launch kernels."""
import argparse,hashlib,json,os,signal,subprocess,time
from pathlib import Path
HERE=Path(__file__).parent.resolve()
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v5/source')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rss_tree(pid):
    try:
        status=Path(f'/proc/{pid}/status').read_text();rss=int(next(l for l in status.splitlines() if l.startswith('VmRSS:')).split()[1])*1024
        return rss+sum(rss_tree(int(p)) for p in Path(f'/proc/{pid}/task/{pid}/children').read_text().split())
    except (FileNotFoundError,ProcessLookupError,StopIteration):return 0

def run(output,core):
    if set(os.sched_getaffinity(0))!={core}:raise ValueError('primary-approved single CPU affinity required')
    if not output.resolve().is_relative_to(Path('/alex/gemma_swe_artifacts')):raise ValueError('compiler outputs must be ART only')
    output.mkdir(parents=True,exist_ok=False);records=[]
    compiler=Path('/usr/local/cuda/bin/nvcc');pins={str(p):digest(p) for p in (compiler.resolve(),HERE/'compile.cu',HERE/'gemma31b_attention.cuh',Path(__file__))}
    for cc in (89,120):
        obj=output/f'gemma31b_attention_sm{cc}.o';deps=output/f'gemma31b_attention_sm{cc}.d'
        command=['/usr/bin/time','-v',str(compiler),'--threads','1','--expt-relaxed-constexpr','-std=c++17','-use_fast_math','-DNDEBUG',f'-arch=sm_{cc}',f'-DMPK_TARGET_CC={cc}','-I'+str(HERE),'-I'+str(STAGE/'include/mirage/persistent_kernel'),'-I'+str(STAGE/'include/mirage/persistent_kernel/tasks/common'),'-MD','-MF',str(deps),'-Xptxas=-v','-c',str(HERE/'compile.cu'),'-o',str(obj)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');start=time.monotonic();peak=0;reason=None
        with (output/f'sm{cc}.stdout').open('w') as stdout,(output/f'sm{cc}.stderr').open('w') as stderr:
            process=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=env,start_new_session=True)
            while process.poll() is None:
                peak=max(peak,rss_tree(process.pid))
                if peak>3*1024**3 or time.monotonic()-start>60:
                    reason='RSS' if peak>3*1024**3 else 'timeout';os.killpg(process.pid,signal.SIGKILL);break
                time.sleep(.05)
            rc=process.wait()
        dep_hashes={}
        if deps.exists():
            for name in deps.read_text().replace('\\\n',' ').split()[1:]:
                path=Path(name)
                if path.is_file():dep_hashes[str(path.resolve())]=digest(path)
        records.append({'target':cc,'argv':command,'returncode':rc,'elapsed_seconds':time.monotonic()-start,'peak_process_tree_RSS_bytes':peak,'termination':reason,'dependency_sha256':dep_hashes,'object_sha256':digest(obj) if obj.exists() else None})
        (output/'receipt.json').write_text(json.dumps({'source_sha256':pins,'CPU_core':core,'threads':1,'RSS_limit_bytes':3*1024**3,'timeout_per_architecture':60,'records':records,'CUDA_runtime_calls':0,'scope':'compile-only actual persistent callbacks, not full scheduler/registrar/numerical proof'},indent=2)+'\n')
        if rc:break
    print(json.dumps([{'target':r['target'],'returncode':r['returncode'],'elapsed':r['elapsed_seconds']} for r in records]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--core',type=int,choices=(30,31),required=True);a=p.parse_args();run(a.output,a.core)

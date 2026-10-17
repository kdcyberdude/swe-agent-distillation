"""Run only after coordinator CPU admission; no CUDA runtime/device execution."""
import argparse,hashlib,json,os,resource,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v4/source')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(output):
    output=Path(output).resolve()
    if not output.is_relative_to('/alex/gemma_swe_artifacts'):raise ValueError('compiler outputs belong on artifact disk')
    output.mkdir(parents=True,exist_ok=False)
    compiler=Path('/usr/local/cuda/bin/nvcc')
    record={'scope':'CPU nvcc compile only: no allocation/device query/model/inference/kernel launch','compiler_sha256':sha(compiler),'source_sha256':{str(p):sha(p) for p in HERE.rglob('*') if p.is_file()},'results':[]}
    for arch in (89,120):
        target=output/f'resident_sm{arch}.o'
        command=['/usr/bin/time','-v',str(compiler),'--threads=1','--expt-relaxed-constexpr','-use_fast_math','-Xcompiler=-fPIC','-rdc=false','-std=c++17','-DNDEBUG',f'-arch=sm_{arch}',f'-DMPK_TARGET_CC={arch}','-DMODE_ONEPASS','-DMPK_E2B_RESIDENT_GREEDY','-DMIRAGE_BACKEND_USE_CUDA']
        includes=[HERE/'patched/include/mirage/persistent_kernel',HERE,STAGE/'include',STAGE/'include/mirage/persistent_kernel',STAGE/'include/mirage/persistent_kernel/tasks/common',STAGE/'include/mirage/persistent_kernel/tasks/ampere']
        command+=['-I'+str(p) for p in includes]
        command+=['-MD','-MF',str(output/f'resident_sm{arch}.d'),'-c',str(HERE/'compile_tasks.cu'),'-o',str(target)]
        before=time.monotonic()
        try:
            process=subprocess.run(command,capture_output=True,text=True,timeout=60,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3)),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            row={'arch':arch,'command':command,'elapsed_seconds':time.monotonic()-before,'returncode':process.returncode,'stdout':process.stdout,'stderr':process.stderr}
            if process.returncode==0:row['object_sha256']=sha(target)
        except subprocess.TimeoutExpired as error:row={'arch':arch,'command':command,'timeout':True,'elapsed_seconds':time.monotonic()-before,'stdout':str(error.stdout),'stderr':str(error.stderr)}
        dep=output/f'resident_sm{arch}.d'
        if dep.exists():
            dependencies=dep.read_text().replace('\\\n',' ').split()[1:]
            row['header_dependency_sha256']={str(Path(x).resolve()):sha(Path(x)) for x in dependencies if Path(x).is_file()}
        record['results'].append(row);(output/'compile_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
        if row.get('returncode')!=0:break
    print(json.dumps({'output':str(output),'results':[{k:v for k,v in r.items() if k not in ('command','stdout','stderr')} for r in record['results']]}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)

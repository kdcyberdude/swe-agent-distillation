"""Primary-only actual pinned-image whole-worker CPU compile, no module loading."""
import argparse,hashlib,importlib.util,json,subprocess,time,os
from pathlib import Path
from derive import STAGE,SOURCE,derive,config
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');GEN=ART/'mpk_qat_fullK_codegen_v11/qat_fullK.cu'
def main(target,output):
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):raise ValueError('Retained CPU compile output must be new/empty')
    generation=json.loads((GEN.parent/'receipt.json').read_text())
    if not generation['symbolic'] or not generation['NEVER_EXECUTE_GENERATED_BINDINGS'] or generation['CUDA_initialized']:raise ValueError('Expected closed CPU-only actual graph evidence')
    if hashlib.sha256(GEN.read_bytes()).hexdigest()!=generation['generated_sha256'][GEN.name]:raise ValueError('Generated source bytes changed')
    spec=importlib.util.find_spec('torch')
    if spec is None:raise ValueError('Original image Torch header metadata missing')
    binary=output/f'qat_fullK_sm{target}.so';native=derive(GEN,binary,spec.origin,config(target))
    command=native+['--threads','1','-MMD','-MF',str(binary)+'.d','-Xptxas=-v','-L/usr/local/cuda/lib64/stubs']
    began=time.monotonic();result=None;timed_out=False
    try:result=subprocess.run(command,capture_output=True,text=True,timeout=120)
    except subprocess.TimeoutExpired as error:
        timed_out=True;(output/'compile.stdout').write_bytes(error.stdout or b'');(output/'compile.stderr').write_bytes(error.stderr or b'')
    if result is not None:(output/'compile.stdout').write_text(result.stdout);(output/'compile.stderr').write_text(result.stderr)
    pinned=[Path(__file__),Path(__file__).parent/'derive.py',SOURCE,GEN,GEN.parent/'receipt.json']
    headers=STAGE/'include/mirage/persistent_kernel/tasks/ampere'
    for name in ('gemma31b_native_cta_rows_v11.cuh','gemma31b_native_epilogue_v11.cuh','gemma31b_ordered_fp32.cuh'):pinned.append(headers/name)
    pinned.extend(p for p in (headers/'gemma31b_native').rglob('*') if p.is_file())
    receipt=dict(native_AST_command=native,command=command,configuration=config(target),returncode=None if result is None else result.returncode,timed_out=timed_out,wall_seconds=time.monotonic()-began,Torch_imports=0,CUDA_runtime_calls=0,CPU_affinity=sorted(os.sched_getaffinity(0)),symbolic_never_execute=True,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in pinned},resource_gate_passed=False)
    if result is not None and result.returncode==0:
        receipt['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
        resource=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',str(binary)],capture_output=True,text=True,timeout=15)
        (output/'resources.stdout').write_text(resource.stdout);(output/'resources.stderr').write_text(resource.stderr);receipt['resource_dump_returncode']=resource.returncode
        dep=Path(str(binary)+'.d')
        if dep.exists():receipt['dependency_file_sha256']=hashlib.sha256(dep.read_bytes()).hexdigest()
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if timed_out or (result is not None and result.returncode):raise SystemExit(124 if timed_out else result.returncode)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',type=int,choices=(89,120),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.target,a.output)

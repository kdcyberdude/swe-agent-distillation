"""Primary-only CPU image compile; command derived from exact native AST."""
import hashlib,importlib.util,json,subprocess,time
from pathlib import Path
from derive import SOURCE,derive,config
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');GEN=ART/'mpk_qwen_codegen_v10/qwen_tasks.cu';OUT=ART/'mpk_qwen_compile_image_v10_sm120'
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--target',type=int,choices=(89,120),required=True);a=p.parse_args()
    global OUT
    OUT=ART/f'mpk_qwen_compile_image_v10_sm{a.target}'
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise ValueError('Exact CPU compile output must be empty')
    spec=importlib.util.find_spec('torch')
    if spec is None:raise ValueError('Actual original image Torch header metadata missing')
    target=OUT/f'qwen_tasks_sm{a.target}.so';native=derive(GEN,target,spec.origin,config(a.target))
    # Instrumentation/linker-only additions do not change native model flags.
    command=native+['--threads','1','-MMD','-MF',str(target)+'.d','-Xptxas=-v','-L/usr/local/cuda/lib64/stubs']
    began=time.monotonic();result=subprocess.run(command,capture_output=True,text=True,timeout=120)
    (OUT/'compile.stdout').write_text(result.stdout);(OUT/'compile.stderr').write_text(result.stderr)
    receipt=dict(native_AST_command=native,command=command,configuration=config(a.target),returncode=result.returncode,wall_seconds=time.monotonic()-began,Torch_imports=0,CUDA_runtime_calls=0,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,GEN,Path(__file__),Path(__file__).parent/'derive.py']},resource_gate_passed=False)
    if result.returncode==0:
        receipt['binary_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        resource=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',str(target)],capture_output=True,text=True,timeout=15)
        (OUT/'resources.stdout').write_text(resource.stdout);(OUT/'resources.stderr').write_text(resource.stderr);receipt['resource_dump_returncode']=resource.returncode
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()

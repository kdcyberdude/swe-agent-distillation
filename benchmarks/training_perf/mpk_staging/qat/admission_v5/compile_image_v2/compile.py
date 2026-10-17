"""Primary-only CPU image compile; command derived from exact native AST."""
import hashlib,importlib.util,json,subprocess,time
from pathlib import Path
from derive import SOURCE,derive,config
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');GEN=ART/'mpk_qat_task126_codegen_v5/qat_two_tiles.cu';OUT=ART/'mpk_qat_task126_compile_image_v6'
def main():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise ValueError('Exact CPU compile output must be empty')
    spec=importlib.util.find_spec('torch')
    if spec is None:raise ValueError('Actual original image Torch header metadata missing')
    target=OUT/'qat_two_tiles_sm120.so';native=derive(GEN,target,spec.origin)
    # Instrumentation/linker-only additions do not change native model flags.
    command=native+['--threads','1','-MMD','-MF',str(target)+'.d','-Xptxas=-v','-L/usr/local/cuda/lib64/stubs']
    began=time.monotonic();result=subprocess.run(command,capture_output=True,text=True,timeout=120)
    (OUT/'compile.stdout').write_text(result.stdout);(OUT/'compile.stderr').write_text(result.stderr)
    receipt=dict(native_AST_command=native,command=command,configuration=config(),returncode=result.returncode,wall_seconds=time.monotonic()-began,Torch_imports=0,CUDA_runtime_calls=0,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,GEN,Path(__file__),Path(__file__).parent/'derive.py']},resource_gate_passed=False)
    if result.returncode==0:
        receipt['binary_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        resource=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',str(target)],capture_output=True,text=True,timeout=15)
        (OUT/'resources.stdout').write_text(resource.stdout);(OUT/'resources.stderr').write_text(resource.stderr);receipt['resource_dump_returncode']=resource.returncode
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()

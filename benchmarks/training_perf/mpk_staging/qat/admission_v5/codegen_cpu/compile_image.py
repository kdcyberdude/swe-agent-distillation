"""Coordinator-only CPU image compiler; no CUDA runtime or Torch import."""
import hashlib,importlib.util,json,subprocess,time
from pathlib import Path
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE=ART/'mpk_staging_v4/source';GEN=ART/'mpk_qat_task126_codegen_v5';OUT=ART/'mpk_qat_task126_compile_image_v5'
def main():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise ValueError('Compile output must be new and empty')
    torch_spec=importlib.util.find_spec('torch')
    if torch_spec is None:raise ValueError('Pinned image Torch headers unavailable')
    torch_include=Path(torch_spec.origin).parent/'include'
    source=GEN/'qat_two_tiles.cu';target=OUT/'qat_two_tiles_sm120.so'
    command=['/usr/local/cuda/bin/nvcc',str(source),'-O3','-lineinfo','-I/usr/include/python3.12',
        '-I'+str(STAGE/'include'),'-I'+str(STAGE/'include/mirage/persistent_kernel'),
        '-I'+str(STAGE/'deps/cutlass/include'),'-I'+str(STAGE/'deps/cutlass/tools/util/include'),'-I'+str(STAGE/'deps/json/include'),'-I'+str(torch_include),
        '-DMAX_WORKER_PER_SCHEDULER=17','-DMIRAGE_USE_CUTLASS_KERNEL=0','-DMPK_GEMMA31B_ORIGINAL_QAT_TILE',
        '-arch=sm_120','-shared','-std=c++20','-rdc=false','-lcuda','-lcudart','-lstdc++fs','-Xcompiler=-fPIC','--expt-relaxed-constexpr',
        '-o',str(target),'-DMPK_TARGET_CC=120','-DMIRAGE_BACKEND_USE_CUDA','-DMODE_ONEPASS','-DMPK_MAX_NUM_BATCHED_REQUESTS=1',
        '-DMPK_MAX_NUM_BATCHED_TOKENS=1','-DMPK_MAX_TOKENS_PER_REQUEST=1','-DMPK_MAX_NUM_PAGES=1024','-DMPK_NUM_KV_GROUPS=1','-DMPK_MAX_SEQ_LENGTH=32768',
        '-DMPK_ENABLE_PROFILING','--threads','1','-MMD','-MF',str(target)+'.d','-Xptxas=-v','-L/usr/local/cuda/lib64/stubs']
    began=time.monotonic();result=subprocess.run(command,capture_output=True,text=True,timeout=120)
    (OUT/'compile.stdout').write_text(result.stdout);(OUT/'compile.stderr').write_text(result.stderr)
    receipt=dict(command=command,returncode=result.returncode,wall_seconds=time.monotonic()-began,Torch_imports=0,GPU_runtime_calls=0,source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest(),str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},resource_gate_passed=False)
    if result.returncode==0:
        receipt['binary_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        resources=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',str(target)],capture_output=True,text=True,timeout=15)
        (OUT/'resources.stdout').write_text(resources.stdout);(OUT/'resources.stderr').write_text(resources.stderr);receipt['resource_dump_returncode']=resources.returncode
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':main()

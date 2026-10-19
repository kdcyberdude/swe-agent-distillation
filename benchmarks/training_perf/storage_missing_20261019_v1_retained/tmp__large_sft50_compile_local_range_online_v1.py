import hashlib,json,os,resource,signal,subprocess,sys,time,traceback
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';sys.path.insert(0,str(R))
directory=A/'local_range_online_CPU_compile_v1';directory.mkdir(exist_ok=False);os.environ['TRITON_CACHE_DIR']=str(directory/'triton_cache')
resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30));resource.setrlimit(resource.RLIMIT_CPU,(120,120));signal.alarm(120)
import torch,triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from benchmarks.training_perf import large_sft_local_range_online_forward as worker
def ref(p):
    with Path(p).open('rb') as f:d=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p),sha256=d)
source=A/'research_sources'/Path(__file__).name
with source.open('xb') as f:f.write(Path(__file__).read_bytes())
signature={k:'*bf16' for k in ('Q','K','V','O')};signature.update({k:'i32' for k in ('T','QS','QROWS','BASE','KTOTAL')})
constants=dict(QH=256,QT=8192,QD=1,KH=2048*256,KT=256,KD=1,VH=2048*256,VT=256,VD=1,OT=8192,OH=256,OD=1,D=256,G=2,W=1024,M=32,N=64)
options=dict(num_warps=8,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=False)
d=dict(schema='large_sft_local_range_online_CPU_compile_v1',source=ref(source),prototype=ref(Path(worker.__file__)),
    test=ref(R/'benchmarks/training_perf/test_large_sft_local_range_online_forward.py'),parent=ref(Path(worker.parent.__file__)),
    signature=signature,constants=constants,options=options,cases=[],success=False,CPU_tests_passed=9,actual_GPU_execution=False,
    numerical_qualified=False,model_admitted=False,MFU_qualified=False)
began=time.monotonic()
try:
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized() and triton.__version__=='3.7.1'
    for arch in (89,120):
        c=triton.compile(ASTSource(worker.kernel(),signature,constexprs=constants),target=GPUTarget('cuda',arch,32),options=options)
        ptx=c.asm['ptx'];assert 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32' in ptx
        assert all(x not in ptx for x in ('tf32','atom.'))
        p=directory/f'sm{arch}.ptx';p.write_text(ptx);b=directory/f'sm{arch}.cubin';b.write_bytes(c.asm['cubin'])
        usage=subprocess.check_output(['/usr/local/cuda-13/bin/cuobjdump','--dump-resource-usage',str(b)],text=True)
        d['cases'].append(dict(architecture=arch,PTX=ref(p),cubin=ref(b),shared_bytes=c.metadata.shared,offline_resources=usage,
            local_load_instructions=ptx.count('ld.local'),local_store_instructions=ptx.count('st.local')))
    assert not torch.cuda.is_initialized();d['success']=True
except BaseException as error:d.update(error=str(error),traceback=traceback.format_exc())
d.update(CPU_seconds=time.monotonic()-began,scope='CPU-only crosscompile unchanged centereddualBF16arithmeticovernewtokenrangeQ/Kbase pointers/masks. Sharedlocalwindow1024/D256/M32N64/8warps/1stage preserved. Querylength/start/Kbase/keylength runtimei32, no pertokenstartconstexprshapeexplosion. No actualGPUwords,accuracy,performance,memoryfit ortrainingqualityqualified. FinalGPUprobe musttest actualstridedQandshort-tailKstrides aswellasproductionrange timing.')
out=A/'local_range_online_CPU_compile_readout_v1.json'
with out.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=ref(out),success=d['success'],error=d.get('error'),CPU_seconds=d['CPU_seconds'],cases=d['cases'])))
if not d['success']:raise SystemExit(1)

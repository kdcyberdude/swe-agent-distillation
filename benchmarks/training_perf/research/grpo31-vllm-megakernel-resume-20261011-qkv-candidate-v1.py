"""Default-off fused native-IR QKV norms + CUDA NeoX RoPE; supplied resident buffers only."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

CUDA=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-qkv-kernel-v1.cu')
GEOMETRIES=((32,16,256,256),(32,4,512,128),(16,8,256,256),(16,2,512,128))

def compile_candidate(output,*,arch,enabled=False):
    if not enabled:raise RuntimeError('Root operation admission required')
    output=Path(output)
    if arch not in ('sm_89','sm_120') or output.exists():raise ValueError('Fresh admitted architecture/build output only')
    cmd=['/usr/local/cuda/bin/nvcc','-O3','-std=c++17','--shared','-Xcompiler=-fPIC','--fmad=true','-arch='+arch,str(CUDA),'-o',str(output)]
    run=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
    if run.returncode:raise RuntimeError(run.stderr[-8192:])
    return dict(command=cmd,source_sha256=hashlib.sha256(CUDA.read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),stderr=run.stderr[-4096:])

def require_disjoint(operands):
    spans=sorted((x.data_ptr(),x.data_ptr()+x.numel()*x.element_size()) for x in operands)
    if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):raise ValueError('Disjoint byte ranges required')

def bind(torch,binary,*,enabled=False):
    if not enabled:raise RuntimeError('Root operation admission required')
    library=ctypes.CDLL(str(Path(binary).resolve()));launch=library.launch_qkv
    launch.argtypes=[ctypes.c_void_p]*8+[ctypes.c_int]*5+[ctypes.c_float,ctypes.c_void_p];launch.restype=ctypes.c_int
    def operation(x,qw,kw,cache,positions,qo,ko,vo,*,Q,KV,D,R,eps=1e-6):
        if (Q,KV,D,R) not in GEOMETRIES or x.ndim!=2 or x.shape[0] not in (1,2):raise ValueError('Exact TP1/TP2 M1/M2 geometry')
        M=x.shape[0]
        if x.shape!=(M,(Q+2*KV)*D) or qw.shape!=(D,) or kw.shape!=(D,) or cache.shape!=(32768,R):raise ValueError('Packed QKV,shared-per-head weights,32768 cache rows required')
        if positions.shape!=(M,) or positions.dtype!=torch.int64 or positions.device!=x.device or not positions.is_contiguous():raise ValueError('Contiguous same-device int64 positions')
        if qo.shape!=(M,Q*D) or ko.shape!=vo.shape or ko.shape!=(M,KV*D):raise ValueError('Exact separate Q/K/V output buffers')
        bf=(x,qw,kw,cache,qo,ko,vo)
        if any(a.dtype!=torch.bfloat16 or a.device.type!='cuda' or a.device!=x.device or not a.is_contiguous() for a in bf):raise ValueError('Resident same-device contiguous BF16 operands')
        operands=(x,qw,kw,cache,positions,qo,ko,vo);require_disjoint(operands)
        code=launch(*(a.data_ptr() for a in operands),M,Q,KV,D,R,eps,torch.cuda.current_stream(x.device).cuda_stream)
        if code:raise RuntimeError('CUDA error '+str(code))
        return qo,ko,vo
    return operation

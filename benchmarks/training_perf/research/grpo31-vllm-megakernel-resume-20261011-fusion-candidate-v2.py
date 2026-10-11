"""Default-off native-arithmetic-intended norm chain fusion; no imports trigger CUDA."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CUDA = HERE / 'grpo31-vllm-megakernel-resume-20261011-fusion-norms-v1.cu'


def compile_candidate(output, *, arch, enabled=False):
    if not enabled:
        raise RuntimeError('Explicit root operation admission required before compilation')
    if arch not in ('sm_89','sm_120'):
        raise ValueError('Only separately admitted workstation architectures')
    output=Path(output)
    if output.exists():
        raise ValueError('Retain each build without overwriting a prior result')
    command=['/usr/local/cuda/bin/nvcc','-O3','-std=c++17','--shared','-Xcompiler=-fPIC',
             '-arch='+arch,'--fmad=true',str(CUDA),'-o',str(output)]
    completed=subprocess.run(command,capture_output=True,text=True,timeout=90)
    if completed.returncode:
        raise RuntimeError('CUDA compile failed: '+completed.stderr[-8192:])
    return {'command':command,'source_sha256':hashlib.sha256(CUDA.read_bytes()).hexdigest(),
            'binary_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'stdout':completed.stdout[-4096:],'stderr':completed.stderr[-4096:]}


def require_disjoint(operands):
    ranges=sorted((a.data_ptr(),a.data_ptr()+a.numel()*a.element_size()) for a in operands)
    if any(left[1]>right[0] for left,right in zip(ranges,ranges[1:])):
        raise ValueError('Operand byte ranges must be disjoint, including contiguous views')


def bind(torch, binary, *, enabled=False):
    if not enabled:
        raise RuntimeError('Explicit root operation admission required')
    lib=ctypes.CDLL(str(Path(binary).resolve()))
    launch=lib.launch_norms
    launch.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int,ctypes.c_float,ctypes.c_float,ctypes.c_void_p]
    launch.restype=ctypes.c_int
    def operation(x,residual,w1,w2,out,residual_out,eps1=1e-6,eps2=1e-6):
        operands=(x,residual,w1,w2,out,residual_out)
        if x.shape not in ((1,5376),(2,5376)) or residual.shape!=x.shape or out.shape!=x.shape or residual_out.shape!=x.shape:
            raise ValueError('Exact admitted M1/M2,H5376 geometry')
        if w1.shape!=(5376,) or w2.shape!=(5376,):
            raise ValueError('Exact two norm weights')
        if any(a.dtype!=torch.bfloat16 or a.device.type!='cuda' or a.device!=x.device or not a.is_contiguous() or a.data_ptr()%16 for a in operands):
            raise ValueError('Aligned resident same-device contiguous BF16 operands')
        require_disjoint(operands)
        code=launch(*(a.data_ptr() for a in operands),x.shape[0],eps1,eps2,torch.cuda.current_stream(x.device).cuda_stream)
        if code:
            raise RuntimeError('CUDA launch error '+str(code))
        return out,residual_out
    return operation

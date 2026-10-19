"""Fixed BF16/F32 D512 causal primal using one pinned FlashInfer FA2 module.

The module is built without fp16 QK reduction. Its base2 LSE is converted
to the natural logarithm consumed by the unchanged native backward.
"""
from pathlib import Path
import math

_module = None
CONFIGS = {'flashinfer_fa2':(32,0,4,512,False)}


def initialize(path):
    global _module
    if _module is not None:raise RuntimeError('One explicitly owned FlashInfer module required')
    import tvm_ffi
    _module = tvm_ffi.load_module(str(Path(path)))


def forward(torch,q,k,v,*,case='flashinfer_fa2'):
    if (case!='flashinfer_fa2' or q.ndim!=4 or q.shape[0]!=1 or q.shape[2:]!=(8,512)
            or k.shape!=q.shape or v.shape!=q.shape or not 0<q.shape[1]<=32768
            or any(t.dtype!=torch.bfloat16 or t.device!=q.device or t.stride(-1)!=1 for t in (q,k,v))):
        raise ValueError('Fixed BF16 BSHD8 D512 causal scale1 contract required')
    if _module is None:raise RuntimeError('Initialize the CPU-qualified pinned module before execution')
    length = q.shape[1]
    query = q.squeeze(0)
    key,value = [t.squeeze(0)[:,:1] if t.stride(2)==0 else t.squeeze(0) for t in (k,v)]
    if key.shape[1]!=value.shape[1]:raise ValueError('Matching native K/V head sharing required')
    output = torch.empty((length,8,512),device=q.device,dtype=torch.bfloat16)
    log2_lse = torch.empty((length,8),device=q.device,dtype=torch.float32)
    temporary = torch.empty(32*2**20,device=q.device,dtype=torch.uint8)
    # Installed FA2 FFI ABI: causal=1, NHD=0, no window/mask/alibi/quantization.
    _module.run(query,key,value,temporary,output,log2_lse,1,0,-1,
                None,None,None,None,0.,1.,1.,1e-4)
    lse = (log2_lse.transpose(0,1)*math.log(2.)).contiguous().unsqueeze(0)
    return output.unsqueeze(0),lse,None


def native():
    try:
        from .small_sft_forward_resources import native as load
    except ImportError:
        from small_sft_forward_resources import native as load
    return load()


def source():return Path(__file__).read_text()

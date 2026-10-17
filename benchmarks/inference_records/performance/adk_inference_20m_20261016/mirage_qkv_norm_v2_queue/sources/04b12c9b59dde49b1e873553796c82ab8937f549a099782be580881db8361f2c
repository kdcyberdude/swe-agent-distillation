"""Stream-correct ABI for the pinned Mirage three-group RMSNorm task."""
import ctypes
import hashlib
from pathlib import Path

import torch


class QKVNorm:
    def __init__(self,directory,record):
        path=Path(directory)/'qkv_norm.so'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['library_sha256']:
            raise ValueError('Mirage norm library changed')
        self.lib=ctypes.CDLL(str(path));self.lib.mirage_qkv_norm.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_float,ctypes.c_void_p]
        self.lib.mirage_qkv_norm.restype=ctypes.c_int
        self.lib.mirage_qkv_hits.argtypes=[ctypes.POINTER(ctypes.c_ulonglong),ctypes.c_void_p];self.lib.mirage_qkv_hits.restype=ctypes.c_int

    def __call__(self,x,qw,kw,ones,last,qheads,kvheads,eps):
        d=qw.numel()
        if (d not in (256,512) or x.shape!=(1,(qheads+2*kvheads)*d) or not x.is_contiguous() or
                any(t.dtype!=torch.bfloat16 or t.device!=x.device or not t.is_contiguous() for t in (x,qw,kw,ones,last)) or
                kw.numel()!=d or ones.numel()!=d or last.shape!=(3,d)):
            raise ValueError('Use original contiguous BF16 B1 QKV and head weights')
        y=torch.empty_like(x);stream=torch.cuda.current_stream(x.device).cuda_stream
        code=self.lib.mirage_qkv_norm(x.data_ptr(),qw.data_ptr(),kw.data_ptr(),ones.data_ptr(),y.data_ptr(),last.data_ptr(),d,qheads,kvheads,eps,stream)
        if code:raise RuntimeError(f'Mirage norm launch failed: {code}')
        return y

    def hits(self,device):
        count=ctypes.c_ulonglong();code=self.lib.mirage_qkv_hits(ctypes.byref(count),torch.cuda.current_stream(device).cuda_stream)
        if code:raise RuntimeError(f'Mirage norm counter failed: {code}')
        return count.value

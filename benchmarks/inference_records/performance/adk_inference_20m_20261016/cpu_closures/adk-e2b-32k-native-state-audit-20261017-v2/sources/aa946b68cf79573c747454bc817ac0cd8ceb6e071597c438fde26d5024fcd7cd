"""Current-stream ABI for the isolated Mirage BF16 softcap unary chain."""
import ctypes
import hashlib
from pathlib import Path

import torch


class Softcap:
    def __init__(self,directory,record):
        path=Path(directory)/'softcap.so'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['library_sha256']:
            raise ValueError('Mirage softcap library changed')
        self.lib=ctypes.CDLL(str(path));self.lib.mirage_softcap.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
        self.lib.mirage_softcap.restype=ctypes.c_int
        self.lib.mirage_softcap_hits.argtypes=[ctypes.POINTER(ctypes.c_ulonglong),ctypes.c_void_p]
        self.lib.mirage_softcap_hits.restype=ctypes.c_int

    def __call__(self,x,last,reciprocal):
        if (x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or not x.numel() or
                last.dtype!=x.dtype or last.device!=x.device or not last.is_contiguous() or
                last.numel()<min(x.numel(),262144) or reciprocal not in (0,1)):
            raise ValueError('Use contiguous BF16 logits and complete first-row snapshot')
        y=torch.empty_like(x);stream=torch.cuda.current_stream(x.device).cuda_stream
        code=self.lib.mirage_softcap(x.data_ptr(),y.data_ptr(),last.data_ptr(),x.numel(),reciprocal,stream)
        if code:raise RuntimeError(f'Mirage softcap launch failed: {code}')
        return y

    def hits(self,device):
        count=ctypes.c_ulonglong();code=self.lib.mirage_softcap_hits(ctypes.byref(count),torch.cuda.current_stream(device).cuda_stream)
        if code:raise RuntimeError(f'Mirage softcap counter failed: {code}')
        return count.value

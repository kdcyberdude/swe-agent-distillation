"""Torch adapter for a hashed, standalone Mirage projection; no runtime codegen."""
import ctypes
import hashlib
from pathlib import Path

import torch


class Projection:
    def __init__(self,directory,record):
        self.k,self.partition_n=record['k'],record['partition_n']
        path=Path(directory)/record['library']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['library_sha256']:
            raise ValueError('Compiled Mirage library changed')
        self.library=ctypes.CDLL(str(path))
        self.library.mirage_launch.argtypes=[ctypes.c_void_p]*5
        self.library.mirage_launch.restype=ctypes.c_int
        self.library.mirage_read_hits.argtypes=[ctypes.POINTER(ctypes.c_ulonglong),ctypes.c_void_p]
        self.library.mirage_read_hits.restype=ctypes.c_int

    def __call__(self,x,weight,last_input):
        if (x.shape!=(1,self.k) or x.dtype!=torch.bfloat16 or not x.is_contiguous()
                or weight.ndim!=2 or weight.shape[1]!=self.k or weight.shape[0]%self.partition_n
                or weight.dtype!=x.dtype or not weight.is_contiguous()
                or not x.is_cuda or x.device!=weight.device or x.device!=last_input.device
                or last_input.shape!=x.shape or last_input.dtype!=x.dtype or not last_input.is_contiguous()):
            raise ValueError('Mirage projection requires contiguous BF16 B1 with complete output partitions')
        result=torch.empty((1,weight.shape[0]),dtype=x.dtype,device=x.device)
        stream=torch.cuda.current_stream(x.device).cuda_stream
        for start in range(0,weight.shape[0],self.partition_n):
            code=self.library.mirage_launch(x.data_ptr(),weight.data_ptr()+start*self.k*2,
                result.data_ptr()+start*2,last_input.data_ptr(),stream)
            if code:
                raise RuntimeError(f'Mirage CUDA launch error {code}')
        return result

    def hits(self,device):
        count=ctypes.c_ulonglong()
        code=self.library.mirage_read_hits(ctypes.byref(count),torch.cuda.current_stream(device).cuda_stream)
        if code:
            raise RuntimeError(f'Mirage counter read error {code}')
        return count.value

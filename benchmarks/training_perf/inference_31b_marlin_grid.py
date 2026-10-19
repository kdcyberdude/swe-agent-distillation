"""Private explicit-grid adapter; only the retained original down projection."""
import ctypes
from pathlib import Path


def grid_size(physical_sms, reserved):
    if physical_sms != 170 or reserved not in (0, 4):
        raise ValueError('This calibration permits only native170 or reserved166')
    return physical_sms-reserved


class GridKernel:
    def __init__(self, native, layer, shim):
        import torch
        import vllm
        from vllm.scalar_type import scalar_types
        self.native=native;self.layer=layer
        self.library=str(Path(vllm.__file__).parent/'_C_stable_libtorch.abi3.so').encode()
        self.shim=ctypes.CDLL(str(shim));self.shim.scalar_id_roundtrip.argtypes=[ctypes.c_int64]
        self.shim.scalar_id_roundtrip.restype=ctypes.c_int64
        for value in (scalar_types.bfloat16.id,scalar_types.uint4b8.id):
            assert self.shim.scalar_id_roundtrip(value)==value
        self.call=self.shim.marlin_grid
        self.call.argtypes=[ctypes.c_char_p]+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_void_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_size_t]
        self.call.restype=ctypes.c_int
        self.physical_sms=torch.cuda.get_device_properties().multi_processor_count
        grid_size(self.physical_sms,0)

    def apply(self, batch, reserved):
        import torch
        m,k=batch.shape;n=5376;device=batch.device.index
        assert k==21504 and m in (1,1024) and batch.dtype==torch.bfloat16 and batch.is_cuda and batch.is_contiguous()
        weight=self.layer.weight_packed;scales=self.layer.weight_scale;locks=self.native.workspace
        assert tuple(weight.shape)==(k//16,n*2) and weight.dtype==torch.int32 and weight.is_contiguous()
        assert tuple(scales.shape)==(k//32,n) and scales.dtype==torch.bfloat16 and scales.is_contiguous()
        assert locks.numel()>=self.physical_sms and locks.dtype==torch.int32
        assert all(t.device==batch.device for t in (weight,scales,locks))
        output=torch.empty((m,n),device=batch.device,dtype=torch.bfloat16)
        # Match the native allocation bound using physical SMs even for smaller grids.
        temporary=torch.empty(self.physical_sms*min((m+15)//16*16,64)*256,device=batch.device,dtype=torch.float32)
        error=ctypes.create_string_buffer(2048)
        result=self.call(self.library,batch.data_ptr(),weight.data_ptr(),output.data_ptr(),temporary.data_ptr(),
            scales.data_ptr(),locks.data_ptr(),m,n,k,device,torch.cuda.current_stream(device).cuda_stream,
            grid_size(self.physical_sms,reserved),error,len(error))
        if result:raise RuntimeError(error.value.decode())
        return output

"""GPU3-only Marlin ABI adapter for the six current grouped projection shapes.

Keep the same installed dispatcher, BF16 operands/output, FP32 reduction,
group32 quantization and non-atomic arithmetic. Only the SM-count argument
changes. New shapes/tails require their operation proof before model binding.
"""
try:
    from .large_sft_marlin_margin_probe import Adapter as Parent
except ImportError:
    from large_sft_marlin_margin_probe import Adapter as Parent

ROWS=(334,357,396,398,413,468,1024)
SHAPES=((16384,5376),(20480,5376),(5376,8192),(5376,16384),(43008,5376),(5376,21504))
SCRATCH=128*64*512


class Adapter(Parent):
    def run(self,torch,a,b,scales,locks,c,temporary,sms):
        m,k=a.shape;n=c.shape[1]
        assert m in ROWS and (n,k) in SHAPES and sms in (128,124)
        assert a.is_cuda and a.device.index==3 and c.shape==(m,n)
        assert all(t.device==a.device and t.is_contiguous() for t in (a,b,scales,locks,c,temporary))
        assert a.dtype==c.dtype==scales.dtype==torch.bfloat16 and b.dtype==locks.dtype==torch.int32
        assert temporary.dtype==torch.float32 and temporary.numel()>=SCRATCH and locks.numel()>=128*4
        assert b.shape==(k//16,n*2) and scales.shape==(k//32,n)
        assert torch.cuda.current_device()==3
        code=self.library.margin_run(*(t.data_ptr() for t in (a,b,c,temporary,scales,locks)),
            m,n,k,3,torch.cuda.current_stream(3).cuda_stream,sms,self.error,len(self.error))
        assert code==0,self.error.value
        return c

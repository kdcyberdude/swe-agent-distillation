"""Actual tensor validation and raw E4M3 bit-view task binding; never quantizes."""
def check(torch,a,w,sa,sw,out):
    m,k=tuple(a.shape)
    if m!=5 or k not in (128,17408):raise ValueError('Require actual M5 original FP8 block128 input')
    for value,shape,dtype in [(a,(5,k),torch.float8_e4m3fn),(w,(64,k),torch.float8_e4m3fn),
            (sa,(5,k//128),torch.float32),(sw,(1,k//128),torch.float32),(out,(5,64),torch.bfloat16)]:
        if tuple(value.shape)!=shape or value.dtype!=dtype or not value.is_contiguous():
            raise ValueError('Original Qwen input representation changed')
        if value.device!=a.device:raise ValueError('All original FP8 task buffers must share one device')
    if a.device.type!='cuda':raise ValueError('Actual MPK binding requires primary-admitted GPU buffers')
    if a.data_ptr()%4 or w.data_ptr()%4:raise ValueError('Original E4M3 raw MMA load alignment requires4 bytes')
    if any(out.untyped_storage().data_ptr()==v.untyped_storage().data_ptr() for v in (a,w,sa,sw)):
        raise ValueError('Original FP8 output aliases inputs')
    return k

def bind(runtime,torch,a,w,sa,sw,out):
    if runtime.mode!='onepass' or runtime._is_compiled or runtime.target_cc not in (89,120):
        raise ValueError('Require fresh actual SM89/SM120 ONEPASS runtime')
    check(torch,a,w,sa,sw,out)
    values=[a.view(torch.uint8),w.view(torch.uint8),sa,sw,out]
    names=['original_E4M3_activation_bytes','original_E4M3_weight_bytes','original_FP32_activation_scale','original_FP32_weight_scale','original_BF16_output']
    tensors=[runtime.attach_input(value,name=name) for value,name in zip(values,names,strict=True)]
    runtime.qwen_original_fp8_n64_layer(*tensors)
    return tensors[-1]

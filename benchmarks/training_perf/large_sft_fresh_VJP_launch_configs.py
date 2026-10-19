"""Bounded launch candidates for the measured GPU4 frozen-VJP geometries.

Keep the existing grouped kernel, BF16 operands/output and FP32 accumulator.
Only block geometry and software-pipeline stages vary. Original64 is a control;
none of the new launches is GPU-qualified or admitted to a model yet.
"""
from types import FunctionType

try:
    from . import large_sft_bf16_linear as parent
except ImportError:
    import large_sft_bf16_linear as parent

CONFIGS={
    'original64_s3':(64,128,32,4,3),
    '64x128_s4':(64,128,32,4,4),
    '64x256_s4':(64,256,32,4,4),
    '128x128_s4':(128,128,32,4,4),
}
assert parent.CONFIGS[(64,128,32)]==(4,3)
CALLS={name:FunctionType(parent.matmul.__code__,{**parent.matmul.__globals__,
    'CONFIGS':{value[:3]:value[3:]}},'matmul') for name,value in CONFIGS.items()}


def matmul(torch,left,right,*,config):
    return CALLS[config](torch,left,right,None,tile=CONFIGS[config][:3])

"""Global59 factory25 token-layer bytes on actual embedding-row proxy inputs.

Same represented input and nonzero LoRA state for full and incremental paths.
The real document2 embeddings are a proxy input to layer59, not its actual
full-model hidden states. Original persistent-PDS query256/global4KV and
FP32prefix dK/dV, shared raw K/V, all cached native projection replay bits,
full layer Y/input/LoRA gradient bytes must pass. No model/MFU admission.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_local_token_layer_probe as parent
    from . import large_sft_global_token_layer as layer
except ImportError:
    import large_sft_local_token_layer_probe as parent
    import large_sft_global_token_layer as layer

base=parent.base


def source():
    original=inspect.getsource(parent.run)
    return layer.parent.attention.replace(original,[
        ('policy.text_model.layers[0].named_parameters()','policy.text_model.layers[59].named_parameters()',1),
        ('assert len(selected)==4','assert len(selected)==2',1),
        ("'sliding_attention')","'full_attention')",1),
        ("schema='large_sft_local_token_layer_bytes_v1'","schema='large_sft_global_token_layer_bytes_v1'",1),
        ('execution=layer.Layer(torch,policy,0,native,total,positions)',
         'execution=layer.Layer(torch,policy,59,native,total,positions)',1),
        ('weights.binding(owner,[0],4*2**30,enabled=True)',
         'weights.binding(owner,[59],4*2**30,enabled=True)',1),
    ])


def run(plan,output):
    namespace={**vars(parent),'layer':layer,'__doc__':__doc__}
    exec(compile(source(),__file__+':global_layer_probe_inverse','exec'),namespace)
    return namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)

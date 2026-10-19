"""Supply the native global range-forward's explicit unused backward state.

Only the warm replay validation call lacked _state=None. Full native control,
all forward/gradient byte gates, statistics and original arithmetic stay intact.
Keep original queued/imported modules immutable; use a corrected probe class.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_global_token_layer_probe as parent
except ImportError:
    import large_sft_global_token_layer_probe as parent


def constructor_source():
    return parent.layer.parent.attention.replace(parent.layer.constructor_source(),[
        ('layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,None,\n'
         '                _start=',
         'layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,None,\n'
         '                _state=None,_start=',1),
    ])


_scope={**vars(parent.layer.parent),'_global_provider':parent.layer.provider}
exec(compile(constructor_source(),__file__+':explicit_forward_state','exec'),_scope)


class Layer(parent.layer.Layer):
    __init__=_scope['__init__']


def run(plan,output):
    namespace={**vars(parent.parent),'layer':SimpleNamespace(Layer=Layer),'__doc__':__doc__}
    exec(compile(parent.source(),__file__+':global_probe','exec'),namespace)
    namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)

"""Isolate SM120 head4 batching with the original query2048 and full products."""
from types import FunctionType

try:
    from . import small_sft_gradient_layout as parent
except ImportError:
    import small_sft_gradient_layout as parent


def build(torch, *, arena=None, register=False):
    def load(path,name):
        module = parent.load(path,name)
        if path.name == 'small_sft_attention_schedule.py':
            assert module.CONFIGS[0] == (2048,4,1)
            module.CONFIGS[0] = (2048,4,4)
        return module
    private = FunctionType(parent.build.__code__,{**vars(parent),'load':load})
    private.__kwdefaults__ = dict(parent.build.__kwdefaults__)
    result = private(torch,column_output=False,arena=arena,register=register)
    assert result.proof['group_heads'] == 4
    result.proof['SM120_head4_query2048'] = True
    return result

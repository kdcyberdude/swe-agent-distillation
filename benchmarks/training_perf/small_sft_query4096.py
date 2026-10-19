"""Trade fewer FP32 prefix updates for larger query chunks under bounded scratch."""
from pathlib import Path
from types import ModuleType

import small_sft_gradient_layout as parent


def build(torch, *, column_output=False, arena=None, register=False):
    if column_output is not False:
        raise ValueError('This screen retains row-output accumulation')
    path = Path(parent.__file__)
    original = path.read_text()
    before = "    schedule = load(HERE/'small_sft_attention_schedule.py', 'gradient_layout_schedule')"
    after = before+'\n    schedule.CONFIGS[0] = (4096,2,1)'
    assert original.count(before)==1 and original.count('group_heads,2048,length')==2
    source = original.replace(before,after,1).replace('group_heads,2048,length','group_heads,4096,length')
    assert source.replace('group_heads,4096,length','group_heads,2048,length').replace(after,before,1)==original
    owned = ModuleType('owned_query4096_provider')
    owned.__file__ = str(path)
    exec(compile(source,__file__+':provider','exec'),owned.__dict__)
    result = owned.build(torch,column_output=False,arena=arena,register=register)
    arch = torch.cuda.get_device_capability()[0]
    assert arch in (8,12) and result.proof['group_heads']==(2 if arch==8 else 1)
    assert 'range(0,length,4096)' in result.source and 'min(start+4096,length)' in result.source
    result.proof.update(query_rows=4096,control_query_rows=2048,
        scope='Only query-prefix schedule and bounded source head batch change. Same full QK/DP/dQ/dK/dV, BF16/F32, per-head cast and compressed stores. Added prefix padding receives no useful-work credit.')
    return result

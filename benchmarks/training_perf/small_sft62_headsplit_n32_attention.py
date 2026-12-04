"""Screened SM89 key32 primal plus the separately qualified SM120 FROST primal."""
from types import FunctionType

import small_sft62_headsplit_attention as parent
import small_sft62_headsplit_w16n32 as candidate

current = parent.current
selected = FunctionType(parent.build.__code__,
    {**parent.build.__globals__,'candidate':candidate},name='selected')


def build(torch,**kwargs):
    result = selected(torch,**kwargs)
    result.proof['headsplit_primal']['scope'] = (
        'SM89 full D512 QK/PV, G2/M64/N32/16warps, full64KiB shared Q. '
        'Every native full backward product remains unchanged.')
    return result

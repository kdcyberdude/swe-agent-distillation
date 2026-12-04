"""Canonical compressed-storage ownership with architecture-selected primals."""
from types import FunctionType

import small_sft_compressed_mlp_scratch_binding as current
import small_sft62_headsplit_attention as provider

create = FunctionType(current.create.__code__,
    {**current.create.__globals__, 'provider':provider}, name='create')
create.__kwdefaults__ = dict(current.create.__kwdefaults__)

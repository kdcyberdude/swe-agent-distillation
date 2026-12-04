"""Keep canonical compressed-storage ownership; select its primal-only provider."""
from types import FunctionType

import small_sft_compressed_mlp_scratch_binding as current
import small_sft62_frost_attention as provider

create = FunctionType(current.create.__code__,
    {**current.create.__globals__, 'provider':provider}, name='create')
create.__kwdefaults__ = dict(current.create.__kwdefaults__)

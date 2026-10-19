"""Validate the prospective cached choices with the actual installed native loader."""
import copy
import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch._inductor.runtime.autotune_cache import _load_cached_autotuning
from torch._inductor.runtime.triton_compat import Config

receipt=json.loads(Path('/inputs/MTP4_cold_canary_autotune_comparison_CPU_v1.json').read_text())
checked=[]
metadata={'num_warps','num_stages','configs_hash','found_by_coordesc','time_taken_ms','triton_cache_hash','extra_options'}
for label in ('MTP4_native','MTP4_canary_failure'):
    rows=receipt['raw_rows'][label]
    assert len(rows)==130
    for row in rows:
        value=row['value'];kwargs={k:v for k,v in value.items() if k not in metadata}
        config=Config(kwargs,num_warps=value['num_warps'],num_stages=value['num_stages'])
        restored=_load_cached_autotuning(copy.deepcopy(value),value['configs_hash'],[config],dict(coordinate_descent_tuning=False))
        assert restored is config and restored.kwargs==kwargs
        checked.append(dict(label=label,relative=row['relative'],native_loader_restores_same_config=True))
value=receipt['raw_rows']['MTP4_native'][0]['value']
assert _load_cached_autotuning(copy.deepcopy(value),'different_configs_hash',[],{}) is None
assert not torch.cuda.is_initialized()
print(json.dumps(dict(CPU_only=True,GPU_devices=0,model_startups=0,source_rows_checked=len(checked),
    restored_configs=checked,hash_mismatch_rejected=True,
    native_loader_sha256=hashlib.sha256(inspect.getsource(_load_cached_autotuning).encode()).hexdigest(),
    scope='Actual native cache parser/compatibility rules, not GPU cache-consumption or output-stability proof. No validation bypass, kernel override, or precision/quality threshold change.')))

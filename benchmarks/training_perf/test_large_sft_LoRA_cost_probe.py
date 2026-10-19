import ast
from pathlib import Path

import pytest

from benchmarks.training_perf import large_sft_LoRA_cost_probe as probe


def test_extract_actual_factory_forward_and_both_lowrank_calls():
    source=probe.forward_source();ast.parse(source)
    assert 'self.lora_B(self.lora_A(x.float())) * self.scaling' in source
    assert 'return self.base_layer(x) + delta.to(x.dtype)' in source
    assert 'Any' not in source and probe.CASES==( ('local_q',8192),('local_v',4096),('global_q',16384))


def test_fixed_no_training_geometry_budget_and_both_architectures():
    plan=dict(physical_gpus=[3,0],GPU_UUIDs=list(range(6)),cases=[list(row) for row in probe.CASES],
        tokens=1024,hidden=5376,rank=32,alpha=64,worker_seconds=120,host_GiB=8,GPU_GiB=4,updates=0,samples=5,calls_per_sample=8)
    assert probe.validate(plan)==plan
    for key,bad in (('physical_gpus',[6,0]),('updates',1),('rank',16),('GPU_GiB',8)):
        with pytest.raises(AssertionError):probe.validate({**plan,key:bad})
    source=Path(probe.__file__).read_text()
    assert "torch.autograd.grad(replay,(x,a.weight,b.weight),incoming)" in source
    assert "with torch.no_grad():genuine=forward(projection,x)" in source
    assert 'MFU_qualified=False' in source and 'actual_SFT_FLOPs_credited=0' in source

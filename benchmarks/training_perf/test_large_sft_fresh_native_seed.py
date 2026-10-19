import inspect
import math
import pytest
import torch

from benchmarks.training_perf import large_sft_fresh_native_seed as candidate
from benchmarks.training_perf import large_sft_run as base


def native_fixture(policy,unused):
    from torch.distributed.fsdp import fully_shard
    generator=torch.Generator(device="cpu").manual_seed(7)
    fully_shard(policy)
    value=torch.empty(policy.lora_A.weight.shape,dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(value,a=math.sqrt(5),generator=generator)
    policy.lora_A.weight.data.copy_(value.to(torch.bfloat16))
    policy.lora_B.weight.data.zero_()
    return policy


def test_original_replicated_loader_changes_only_the_declared_cpu_seed():
    import ast
    path=base.ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
    tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='init_policy')
    # Read the actual loader without importing its GPU-policy dependencies.
    original=ast.get_source_segment(path.read_text(),node)
    before='torch.Generator(device="cpu").manual_seed(7)'
    assert original.count(before)==1
    changed=original.replace(before,before.replace('(7)','(11)'),1)
    assert changed.replace(before.replace('(7)','(11)'),before,1)==original
    assert 'elif source in keys:' in changed and 'value = value.to(dtype=torch.bfloat16)' in changed
    for seed in (7,11):
        assert candidate.source(native_fixture,seed).replace(f'manual_seed({seed})','manual_seed(7)',1)==inspect.getsource(native_fixture)
    for seed in (0,True,7.,12):
        with pytest.raises(AssertionError):candidate.source(native_fixture,seed)


def test_actual_native_ast_seam_keeps_parameter_identity_rng_isolation_and_seed_bytes():
    scheduler=base.load(base.RESEARCH/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py','fresh_seed_native_scheduler_CPU_test')
    calls=[]
    def shard(policy,**kwargs):
        assert kwargs['ignored_params']==set(policy.parameters())
        calls.append(tuple(policy.parameters()))
    def policy():
        result=torch.nn.Module()
        result.add_module('lora_A',torch.nn.Linear(8,8,bias=False,dtype=torch.bfloat16))
        result.add_module('lora_B',torch.nn.Linear(8,8,bias=False,dtype=torch.bfloat16))
        return result
    seven,eleven,again=policy(),policy(),policy()
    before=torch.get_rng_state().clone()
    for item,seed in ((seven,7),(eleven,11),(again,11)):
        parameters=tuple(item.parameters())
        initialize=candidate.initialize(scheduler,native_fixture,shard,seed=seed)
        assert initialize(item,None) is item
        assert all(a is b for a,b in zip(parameters,item.parameters(),strict=True))
    assert torch.equal(before,torch.get_rng_state()) and len(calls)==3
    assert not torch.equal(seven.lora_A.weight,eleven.lora_A.weight)
    assert torch.equal(eleven.lora_A.weight,again.lora_A.weight)
    assert not bool(seven.lora_B.weight.count_nonzero()) and not bool(eleven.lora_B.weight.count_nonzero())

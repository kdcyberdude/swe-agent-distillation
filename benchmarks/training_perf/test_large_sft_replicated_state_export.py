import json

import pytest
import torch

from benchmarks.training_perf import large_sft_replicated_state_export as worker


def state():
    p=torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.bfloat16))
    optimizer=torch.optim.AdamW([p],lr=1e-5)
    p.grad=torch.ones_like(p);optimizer.step()
    return [p],['layer.lora_A'],optimizer


def test_digest_covers_adam_bytes_names_and_finite_values():
    parameters,names,optimizer=state();p=parameters[0]
    original=worker.digest(parameters,names,optimizer)
    assert worker.digest(parameters,names,optimizer)==original
    optimizer.state[p]['exp_avg'][0]+=1
    assert worker.digest(parameters,names,optimizer)!=original
    assert worker.digest(parameters,['other.lora_A'],optimizer)!=worker.digest(parameters,names,optimizer)
    optimizer.state[p]['exp_avg'][0]=float('nan')
    with pytest.raises(RuntimeError,match='Nonfinite'):worker.digest(parameters,names,optimizer)


def test_replica_paths_retain_native_metadata_and_one_inode(tmp_path,monkeypatch):
    parameters,names,optimizer=state()
    monkeypatch.setattr(worker.native.dist,'is_initialized',lambda:True)
    monkeypatch.setattr(worker.native.dist,'get_world_size',lambda:6)
    worker.native.export_training_state(parameters,names,optimizer,tmp_path,0)
    proof={'replica_tensor_sha256':['equal']*6}
    for rank in range(6):worker.link_replica(tmp_path,rank,proof)
    assert len({(tmp_path/f'rank{r}.training-state.safetensors').stat().st_ino for r in range(6)})==1
    for rank in range(6):
        metadata=json.loads((tmp_path/f'rank{rank}.training-state.json').read_text())
        assert metadata['rank']==rank and metadata['parameter_names']==names
        assert metadata['tensors']['optimizer_0_exp_avg']['optimizer_key']=='exp_avg'
        assert metadata['shared_export']==proof


def test_unequal_replica_prevents_any_export(tmp_path,monkeypatch):
    monkeypatch.setattr(worker.dist,'is_initialized',lambda:True)
    monkeypatch.setattr(worker.dist,'get_world_size',lambda:6)
    monkeypatch.setattr(worker.dist,'get_rank',lambda:0)
    def gather(rows,value):rows[:]=[value]*5+['different']
    monkeypatch.setattr(worker.dist,'all_gather_object',gather)
    with pytest.raises(AssertionError,match='replicas differ'):
        worker.export_training_state(*state(),tmp_path,0)
    assert list(tmp_path.iterdir())==[]


def test_equal_replicas_export_one_complete_native_endpoint(tmp_path,monkeypatch):
    monkeypatch.setattr(worker.dist,'is_initialized',lambda:True)
    monkeypatch.setattr(worker.dist,'get_world_size',lambda:6)
    monkeypatch.setattr(worker.dist,'get_rank',lambda:0)
    monkeypatch.setattr(worker.dist,'all_gather_object',lambda rows,value:rows.__setitem__(slice(None),[value]*6))
    monkeypatch.setattr(worker.dist,'barrier',lambda:None)
    metadata=worker.export_training_state(*state(),tmp_path,0)
    assert metadata['shared_export']['all_adapter_and_tensor_Adam_bytes_equal']
    assert len(list(tmp_path.glob('*.safetensors')))==1
    assert {'parameter_0','optimizer_0_step','optimizer_0_exp_avg','optimizer_0_exp_avg_sq'}==set(metadata['tensors'])

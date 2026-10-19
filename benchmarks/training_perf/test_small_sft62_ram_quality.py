"""Anonymous immutable state transport, exact metadata and no disk binary artifact."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import small_sft62_ram_quality as quality
import small_sft62_sustained_worker as worker
import training_state


def state(tmp_path):
    parameters = [torch.nn.Parameter(torch.tensor([i/100], dtype=torch.bfloat16)) for i in range(100)]
    names = [f'layer{i}.lora_A.weight' for i in range(100)]
    optimizer = SimpleNamespace(state={p:dict(step=torch.tensor(17.),
        exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)) for p in parameters})
    with worker.evidence_only_exports(torch, training_state, {}):
        metadata = training_state.export_training_state(parameters, names, optimizer, tmp_path, 2)
    # Model the original replicated cohort without starting a CPU process group.
    metadata['world_size'] = 6
    (tmp_path/'rank2.training-state.json').write_text(json.dumps(metadata))
    tensors = {}
    for i,p in enumerate(parameters):
        tensors[f'parameter_{i}'] = p.detach().clone()
        tensors.update({f'optimizer_{i}_{k}':v.clone() for k,v in optimizer.state[p].items()})
    return tensors, tmp_path/'rank2.training-state.json', metadata


def test_sealed_roundtrip_and_close(tmp_path):
    tensors, path, metadata = state(tmp_path)
    with quality.sealed_state(tensors) as fd:
        endpoint = quality.ram_endpoint(fd, path)
        assert endpoint[0] == 'candidate' and endpoint[3] == metadata
        with pytest.raises(PermissionError):
            os.write(fd, b'changed')
    with pytest.raises(OSError):
        os.fstat(fd)
    assert [p.name for p in tmp_path.iterdir()] == ['rank2.training-state.json']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation', ('hash', 'nonfinite', 'step', 'world'))
def test_actual_snapshot_mismatch_rejected(tmp_path, mutation):
    tensors, path, metadata = state(tmp_path)
    if mutation == 'hash':
        metadata['tensors']['parameter_0']['sha256'] = '0'*64
        path.write_text(json.dumps(metadata))
    elif mutation == 'nonfinite':
        tensors['parameter_0'].fill_(float('nan'))
    elif mutation == 'step':
        tensors['optimizer_0_step'].fill_(18)
    else:
        metadata['world_size'] = 1
        path.write_text(json.dumps(metadata))
    with quality.sealed_state(tensors) as fd, pytest.raises(ValueError):
        quality.ram_endpoint(fd, path)


def test_disk_payload_rejected(tmp_path):
    tensors, path, _ = state(tmp_path)
    descriptor = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match='anonymous RAM'):
            quality.ram_endpoint(descriptor, path)
    finally:
        os.close(descriptor)

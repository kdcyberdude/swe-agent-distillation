"""Retain one physical endpoint after proving all six adapter/Adam replicas equal."""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

try:
    from . import training_state as native
except ImportError:
    import training_state as native


def digest(parameters,names,optimizer):
    assert len(parameters)==len(names) and len(set(names))==len(names)
    state=hashlib.sha256()
    for index,(name,parameter) in enumerate(zip(names,parameters)):
        assert parameter.requires_grad and 'lora_' in name and not isinstance(parameter,DTensor)
        values=[(f'parameter_{index}',parameter)]
        values.extend((f'optimizer_{index}_{key}',value) for key,value in sorted(optimizer.state[parameter].items())
            if isinstance(value,torch.Tensor))
        for key,value in values:
            assert not isinstance(value,DTensor)
            local,metadata=native.tensor_record(value)
            header=json.dumps(dict(key=key,parameter_name=name,metadata=metadata),sort_keys=True).encode()
            state.update(len(header).to_bytes(8,'little'));state.update(header)
            state.update(local.reshape(-1).view(torch.uint8).numpy().tobytes())
            del local
    return state.hexdigest()


def link_replica(output,rank,proof):
    output=Path(output)
    metadata=json.loads((output/'rank0.training-state.json').read_text())
    assert metadata['world_size']==6 and metadata['full_adapter_file'] is None
    assert all(not row['distributed'] for row in metadata['tensors'].values())
    if rank:
        os.link(output/'rank0.training-state.safetensors',output/f'rank{rank}.training-state.safetensors')
    metadata.update(rank=rank,shared_export=proof)
    (output/f'rank{rank}.training-state.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def export_training_state(parameters,names,optimizer,output,rank,*,gather_adapters=False):
    assert not gather_adapters and dist.is_initialized() and dist.get_world_size()==6
    assert rank==dist.get_rank() and 0<=rank<6
    local=digest(parameters,names,optimizer);replicas=[None]*6
    dist.all_gather_object(replicas,local)
    assert replicas==[local]*6,'Adapter/Adam replicas differ; shared export forbidden'
    proof=dict(canonical_rank=0,replica_tensor_sha256=replicas,
        all_adapter_and_tensor_Adam_bytes_equal=True,physical_state_files=1,
        scope='Endpoint only; outside update clocks. Frozen base weights are never exported.')
    if rank==0:
        native.export_training_state(parameters,names,optimizer,output,rank,gather_adapters=False)
        metadata=link_replica(output,rank,proof)
    dist.barrier()
    if rank:metadata=link_replica(output,rank,proof)
    dist.barrier()
    return metadata

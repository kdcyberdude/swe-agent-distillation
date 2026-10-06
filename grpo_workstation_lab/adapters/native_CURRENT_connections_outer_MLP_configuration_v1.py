"""CPU-only exact worker environment, configured before any Torch import."""
import hashlib
import json
import os
from pathlib import Path
import sys

CONNECTIONS_BY_RANK=(8,8,32,32,32,8)
UUIDS=('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU-1738707b-dfa6-96df-839a-a291d4272011')
BUSES=('00000000:01:00.0','00000000:02:00.0','00000000:21:00.0',
    '00000000:C1:00.0','00000000:C2:00.0','00000000:E1:00.0')
CONFIGURATION={'stream_count_by_physical_rank':[32]*6,
    'compute_connections_by_physical_rank':list(CONNECTIONS_BY_RANK),'copy_connections_by_physical_rank':[8]*6}
IDENT='RESUMNATIVEK6UPDATECURRENTCONNECTIONSOUTERMLP1'
_CONFIGURED=None

def require(ok,message):
    if not ok:raise RuntimeError(message)

def configure_worker(manifest_path):
    global _CONFIGURED
    require('torch' not in sys.modules and _CONFIGURED is None,'One fresh worker BEFORE Torch import required')
    raw=Path(manifest_path).read_bytes();manifest=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
    request=manifest['resource_request'];admission=json.loads((Path(request['artifact_root'])/'parent_admission_v1.json').read_text())
    rank=int(os.environ['LOCAL_RANK'])
    require(0<=rank<6 and os.environ['RANK']==str(rank) and os.environ['WORLD_SIZE']=='6'
        and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3,4,5'
        and manifest['id']==IDENT and manifest['controlled_arm']=='candidate'
        and request['physical_gpu_indices']==list(range(6)) and request['gpu_uuids']==list(UUIDS)
        and manifest['connections_execution']['configuration']==CONFIGURATION
        and admission['manifest_sha256']==digest and admission['source_sha256']==manifest['source_sha256']
        and admission['root_authorized_once'] is admission['all_selected_GPUs_released_before_launch'] is True
        and admission['production_admission'] is admission['input_consumption'] is False,
        'Exact saved admission, manifest and original PCI-ordered six-rank roster required before Torch')
    own=Path(__file__).resolve();root=own.parents[2]
    require(manifest['source_sha256'].get(str(own.relative_to(root)))==hashlib.sha256(own.read_bytes()).hexdigest(),
        'Pre-Torch configuration source must be immutable-manifest pinned')
    require(os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')=='8' and os.environ.get('CUDA_DEVICE_MAX_COPY_CONNECTIONS')=='8',
        'Owned parent must declare compute8/COPY8 before coordinator/torchrun imports')
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']=str(CONNECTIONS_BY_RANK[rank])
    _CONFIGURED={'rank':rank,'physical_index':rank,'GPU_uuid':UUIDS[rank],'pci_bus_id':BUSES[rank],
        'manifest_sha256':digest,'before_Torch_import':True,
        'CUDA_DEVICE_MAX_CONNECTIONS':str(CONNECTIONS_BY_RANK[rank]),'CUDA_DEVICE_MAX_COPY_CONNECTIONS':'8'}
    return dict(_CONFIGURED)

def snapshot():
    require(_CONFIGURED is not None,'Worker environment was not configured before Torch')
    require(all(os.environ.get(key)==_CONFIGURED[key] for key in
        ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS')),'Configured environment changed after import')
    return dict(_CONFIGURED)

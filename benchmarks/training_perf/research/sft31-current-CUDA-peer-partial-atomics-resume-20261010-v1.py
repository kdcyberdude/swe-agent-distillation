"""Query the separate partial-atomic flag, without contexts or GPU work."""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

here = Path(__file__).resolve().parent
prior_path = here / 'sft31-current-CUDA-peer-capabilities-resume-20261010-v1.json'
prior_bytes = prior_path.read_bytes()
prior = json.loads(prior_bytes)
driver = ctypes.CDLL('libcuda.so.1')
def call(name, *args):
    status = getattr(driver, name)(*args)
    if status:
        raise RuntimeError(f'{name}: CUDA driver status {status}')
call('cuInit', 0)
count = ctypes.c_int(); call('cuDeviceGetCount', ctypes.byref(count))
assert count.value == 6
for index, card in enumerate(prior['cards']):
    identity = (ctypes.c_ubyte * 16)()
    call('cuDeviceGetUuid_v2', ctypes.byref(identity), index)
    assert 'GPU-'+str(uuid.UUID(bytes=bytes(identity))) == card['UUID']
edges = []
for edge in prior['directed_edges']:
    value = ctypes.c_int()
    call('cuDeviceGetP2PAttribute', ctypes.byref(value), 5, edge['source'], edge['target'])
    edges.append(dict(source=edge['source'],target=edge['target'],partial_native_atomics_supported=value.value))
receipt = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
    prior_capabilities=dict(path=str(prior_path),sha256=hashlib.sha256(prior_bytes).hexdigest()),
    query_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    directed_edges=edges, contexts_created=0, GPU_allocations=0, kernels_launched=0,
    scope='Reported CUDA partial native peer-atomic capability only; no executed atomic/ordering or performance test.')
path = here / 'sft31-current-CUDA-peer-partial-atomics-resume-20261010-v1.json'
with path.open('x') as stream:
    json.dump(receipt,stream,indent=2); stream.write('\n')
print(json.dumps(dict(receipt=str(path),partial_supported_edges=sum(e['partial_native_atomics_supported'] for e in edges))))

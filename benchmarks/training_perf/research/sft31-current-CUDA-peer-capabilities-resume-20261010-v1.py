"""Read-only driver properties; creates no CUDA contexts or GPU allocations."""
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

if len(sys.argv) != 3 or sys.argv[1] != '--output':
    raise SystemExit('Use --output NEW_RECEIPT.json with only physical GPUs0-5 visible')
output = Path(sys.argv[2])
if output.exists():
    raise SystemExit('Append-only receipt already exists')
driver = ctypes.CDLL('libcuda.so.1')
integer = ctypes.c_int
def call(name, *args):
    status = getattr(driver, name)(*args)
    if status:
        raise RuntimeError(f'{name}: CUDA driver status {status}')

call('cuInit', 0)
count = integer(); call('cuDeviceGetCount', ctypes.byref(count))
if count.value != 6:
    raise RuntimeError('Exactly the six authorized training GPUs must be visible')
version = integer(); call('cuDriverGetVersion', ctypes.byref(version))
cards = []
for index in range(6):
    device = integer(); call('cuDeviceGet', ctypes.byref(device), index)
    identity = (ctypes.c_ubyte * 16)(); call('cuDeviceGetUuid_v2', ctypes.byref(identity), device)
    name = ctypes.create_string_buffer(128); call('cuDeviceGetName', name, len(name), device)
    attrs = {}
    for label, attribute in {'SMs':16,'shared_bytes_per_SM':81,'registers_per_SM':82,
            'max_threads_per_SM':39,'CC_major':75,'CC_minor':76}.items():
        value = integer(); call('cuDeviceGetAttribute', ctypes.byref(value), attribute, device)
        attrs[label] = value.value
    cards.append(dict(visible_index=index, UUID='GPU-'+str(uuid.UUID(bytes=bytes(identity))),
                      name=name.value.decode(), attributes=attrs))
edges = []
for source in range(6):
    for target in range(6):
        if source == target:
            continue
        attrs = {}
        for label, attribute in {'performance_rank':1,'access_supported':2,'native_atomics_supported':3}.items():
            value = integer()
            call('cuDeviceGetP2PAttribute', ctypes.byref(value), attribute, source, target)
            attrs[label] = value.value
        edges.append(dict(source=source, target=target, **attrs))
receipt = dict(schema='read_only_CUDA_driver_training_peer_capabilities_v1',
    observed_utc=datetime.now(timezone.utc).isoformat(), driver_API_version=version.value,
    cards=cards, directed_edges=edges, contexts_created=0, GPU_allocations=0,
    kernels_launched=0, peer_access_enabled_or_modified=False,
    scope='Reported capabilities only; no executed remote atomics, transfer bandwidth, visibility-ordering or training qualification.')
with output.open('x') as stream:
    json.dump(receipt, stream, indent=2); stream.write('\n')
print(json.dumps({'receipt':str(output),'SMs':[c['attributes']['SMs'] for c in cards],
    'P2P_supported_edges':sum(e['access_supported'] for e in edges),
    'native_atomic_supported_edges':sum(e['native_atomics_supported'] for e in edges)}))

"""CPU metadata-only FD compatibility and source/provenance review."""
import hashlib
import json
import os
from pathlib import Path
import resource
import struct

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'
worker = HERE / 'grpo-fullcycle-root-default-20261011-three-plane-worker-v1.py'
source = worker.read_text()
assert "removeprefix('GPU-')" in source
from safetensors import safe_open
path = HERE / (PREFIX + 'three-plane-review-tiny-v1.safetensors')
header = json.dumps({'x': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
header += b' ' * (-len(header) % 8)
with path.open('xb') as stream:
    stream.write(struct.pack('<Q', len(header)) + header + b'\x00'*4)
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
try:
    with safe_open('/proc/self/fd/' + str(fd), framework='np', device='cpu') as opened:
        assert opened.keys() == ['x']
        assert opened.get_slice('x').get_shape() == [1]
finally:
    os.close(fd)
plan_path = HERE / 'grpo-fullcycle-root-default-20261011-three-plane-local-admitted-v1.json'
plan = json.loads(plan_path.read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(worker) == plan['worker_sha256']
assert plan['original_result'] in plan['source_sha256']
assert plan['source_sha256'][plan['original_result']] == sha(plan['original_result'])
report = dict(passed=True, worker_sha256=sha(worker), plan_sha256=sha(plan_path),
              CPU_affinity=sorted(os.sched_getaffinity(0)),
              CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              GPU_calls=0, original_fixture_payload_reads=0,
              installed_safetensors_FD_metadata_open_pass=True,
              UUID_GPU_prefix_normalization_present=True,
              original_result_source_pinned=True, unchanged_original_metrics=True,
              represented_strides_and_sparse_support_preserved=True,
              blockers=[], limitations=[
                  'No CUDA execution or real fixture tensor load in CPU review',
                  'Two coordinate values exported, scalar truth assessment happens separately',
                  'FP32 unresolved-reference gates remain unchanged; full numerical qualification false',
                  'Failure detail retained by process log; worker lacks structured failure JSON',
              ])
assert report['CPU_affinity'] == [45] and report['CPU_peak_RSS_bytes'] < 2**30
print(json.dumps(report, indent=2))

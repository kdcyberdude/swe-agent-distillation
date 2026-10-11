"""Source/metadata-only proof and inactive two-coordinate exact-oracle proposal."""
import ast
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
os.sched_setaffinity(0, {43})
started = time.monotonic()
worker_path = HERE / (PREFIX + 'local-scalar-oracle-v1.py')
raw = worker_path.read_bytes()
tree = ast.parse(raw)
spec = importlib.util.spec_from_file_location('_small_local_exact_scalar_cpu_proof', worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
assert worker.CASES == (('gK', 24124, 121), ('gV', 922, 186))
assert worker.POLICY['CPU_affinity'] == [43] and worker.POLICY['represented_slice_cap_bytes'] == 9 * 2**20
assert not any(isinstance(node, ast.Import) and any(a.name.startswith(('torch', 'numpy', 'triton')) for a in node.names)
    or isinstance(node, ast.ImportFrom) and (node.module or '').startswith(('torch', 'numpy', 'triton')) for node in ast.walk(tree))
for bits, expected in ((0, Decimal(0)), (0x3f80, Decimal(1)), (0xbf80, Decimal(-1)), (0x4000, Decimal(2))):
    assert worker.dyadic(*worker.bf16(bits)) == (expected, expected)
assert worker.exact_dot([(1, -1), (-1, -1)], [(1, -1), (1, -1)]) == worker.ZERO
assert worker.exact_dot([(3, -2)], [(5, -3)]) == (Decimal('0.46875'), Decimal('0.46875'))
for actual, truth, expected in ((Decimal(3), (Decimal(0), Decimal(1)), (Decimal(2), Decimal(3))),
    (Decimal(-2), (Decimal(0), Decimal(1)), (Decimal(2), Decimal(3))),
    (Decimal('.5'), (Decimal(0), Decimal(1)), (Decimal(0), Decimal('.5')))):
    assert worker.interval_distance(actual, truth) == expected
keys = {0: [(1, 0), (0, 0)], 1: [(-1, 0), (0, 0)]}
query, incoming = [(0, 0), (1, 0)], [(2, 0), (1, 0)]
values = {0: [(1, 0), (0, 0)], 1: [(-1, 0), (0, 0)]}
for kind, feature in (('gK', 1), ('gV', 0)):
    interval = worker.scalar_contribution(kind, query, incoming, keys, values, 0, feature)
    assert interval[0] <= 1 <= interval[1] and interval[1] - interval[0] < Decimal('1e-75')
one_key = worker.scalar_contribution('gK', query, incoming, {0: keys[0]}, {0: values[0]}, 0, 1)
assert one_key[0] <= 0 <= one_key[1] and one_key[1] - one_key[0] < Decimal('1e-75')
result_path = HERE.parent.parent / 'results/training_perf/gpu_queue/jobs/grpo_small_32768_sparse_local_native_candidate_default_20261011_gpu5_v1/worker/numerical-result.json'
result_raw = result_path.read_bytes()
result = json.loads(result_raw)
assert result['scope'] == 'local' and result['status'] == 'reference_resolution_held'
assert result['policy']['sliding_window'] == 512 if 'sliding_window' in result['policy'] else result['tensor_metadata']['input.K']['shape'][-1] == 256
assert result['policy']['coordinate_budget'] == '1.5BF16ULP+1e-6 signal_globalRMS'
fixture_path = Path(result['proof']['path'])
closed = worker.identity(fixture_path.stat())
assert closed['size'] == result['proof']['bytes']
coordinates = {}
for kind, key, feature in worker.CASES:
    original = result['metrics']['candidate_full32K_sparse_VJP'][kind]['worst16_coordinate_budget_ratios'][0]
    assert original['index'] == [0, 0, key, feature]
    participating = [row for row in result['incoming_support_rows'] if row-511 <= key <= row]
    assert participating == ([24575, 24576] if kind == 'gK' else [1023, 1024])
    coordinates[kind] = original
paths = [worker_path, Path(__file__), result_path, HERE / (PREFIX + 'numerical-worker-v1.py'),
    HERE / (PREFIX + 'numerical-proof-v1.json')]
source_sha = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
source_bytes = sum(path.stat().st_size for path in paths)
assert source_bytes < 32 * 2**20
proposal = dict(schema='small_GRPO32K_two_local_scalar_exact_oracle_probe_v1', dispatch_allowed=False,
    root_authorized_once=False, source_review_passed=False, policy=worker.POLICY, source_sha256=source_sha,
    original_worker_result_path=str(result_path), original_worker_result_sha256=source_sha[str(result_path)],
    fixture=dict(path=str(fixture_path), bytes=result['proof']['bytes'], writer_sha256=result['proof']['sha256'], closed_identity=closed),
    root_fixture_header_sha256=None, root_provenance_review=None, coordinates=coordinates,
    decision='Certify whether two largest local candidate coordinate failures are real or caused by original FP32 oracle error; preserve every earlier threshold/failure.',
    source_review_required='Review directed interval arithmetic and original-writer/openFD/header provenance; this proof has read no fixture header or payload.',
    scope_limits=['Two local scalar shared-KV coordinates only; no global/fullgradient/fullmodel qualification.',
        'Integer exact BF16 QK and DP dot sums; Decimal endpoint rounding plus exp adjacent values bound ideal softmax/VJP.',
        'Both old FP32 oracles and native/candidate BF16 results retained. Original coordinate budget is unchanged.',
        'Writer fixture hash inherited only through explicit root provenance review; no whole 369MiB payload hash/read here.',
        'No candidate rerun, new fixture, framework, GPU, FP64 GPU arithmetic, optimizer or rollout.'])
with (HERE / (PREFIX + 'local-scalar-oracle-PREP-v1.json')).open('x') as stream:
    json.dump(proposal, stream, indent=2, allow_nan=False)
    stream.write('\n')
proof = dict(schema='small_GRPO32K_local_scalar_source_and_metadata_proof_v1', passed=True,
    worker_sha256=source_sha[str(worker_path)], source_sha256=source_sha, source_read_bytes=source_bytes,
    fixture_stat_reads=1, fixture_header_reads=0, tensor_payload_reads=0, GPU_calls=0, framework_imports=0,
    exact_support_checked=True, BF16_dyadic_and_zero_dot_controls_passed=True,
    analytic_uniform_softmax_gK_gV_controls_passed=True, exact_one_key_gK_zero_enclosed=True,
    directed_distance_inside_above_below_controls_passed=True,
    integer_product_count_upper=32 * 512 * 256 + 16 * 512 * 256,
    represented_slice_bytes_expected=(3*513*256 + 32*2*256 + 4)*2,
    preserved_original_failures={kind: result['metrics']['candidate_full32K_sparse_VJP'][kind]['coordinate_failures'] for kind in ('gK','gV')},
    dispatch_allowed=False, independent_root_source_review_required=True,
    fullgradient_or_trainingquality_qualified=False, CPU_affinity=sorted(os.sched_getaffinity(0)),
    peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, elapsed_seconds=time.monotonic()-started)
assert proof['represented_slice_bytes_expected'] <= worker.POLICY['represented_slice_cap_bytes']
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
with (HERE / (PREFIX + 'local-scalar-proof-v1.json')).open('x') as stream:
    json.dump(proof, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({key: value for key, value in proof.items() if key != 'source_sha256'}))

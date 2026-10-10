"""Bounded CPU-only validation of installed Torch activity-filter compatibility."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import tempfile
import time
import urllib.request

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'sft31-current-combined-route-profile-resume-20261010-'
TORCH = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch'
COMMIT = 'cf30153c4c131c8164ee7798e5022d810682e2cb'
PRIMARY_URL = f'https://raw.githubusercontent.com/pytorch/pytorch/{COMMIT}/torch/csrc/profiler/kineto_shim.cpp'
COST = H / (PREFIX + 'activity-filter-CPU-compatibility-v1-cost.json')
READ_CAP = 32 * 2**20
FILE_CAP = 2**20
logical_bytes = 0
pins = {}
start = time.perf_counter()
resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_CAP, FILE_CAP))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    global logical_bytes
    path = Path(path)
    require(path.stat().st_size <= FILE_CAP, 'Per-file bounded source read')
    data = path.read_bytes()
    logical_bytes += len(data)
    require(logical_bytes <= READ_CAP, '32MiB source/metadata bound')
    pins[str(path)] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return data.decode()

require(os.sched_getaffinity(0) == {45}, 'CPU45 only')
require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Empty CUDA visibility')
require(all(os.environ.get(key) == '1' for key in
    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'One math thread')
require(COST.stat().st_mode & 0o222 == 0, 'Cost frozen before framework import')
cost = json.loads(read(COST))
require(cost['framework_CPU_import_authorized'] and cost['native_profiler_contexts_cap'] == 3, 'Exact declared CPU-only cost')

worker1 = read(H / (PREFIX + 'worker-v1.py'))
worker2 = read(H / (PREFIX + 'worker-v2.py'))
profiler = read(TORCH / 'profiler/profiler.py')
autograd = read(TORCH / 'autograd/profiler.py')
api = read(TORCH / '_C/_profiler.pyi')
header = read(TORCH / 'include/kineto/ActivityType.h')
version = read(TORCH / 'version.py')
require(COMMIT in version and "2.13.0+cu130" in version, 'Exact installed backend git version')
with urllib.request.urlopen(PRIMARY_URL, timeout=8) as response:
    primary_bytes = response.read(FILE_CAP + 1)
require(len(primary_bytes) <= FILE_CAP, 'Primary source oneMiB cap')
logical_bytes += len(primary_bytes)
primary = primary_bytes.decode()
primary_pin = dict(URL=PRIMARY_URL, bytes=len(primary_bytes),
    sha256=hashlib.sha256(primary_bytes).hexdigest(), installed_git_version=COMMIT)

def group(name):
    body = re.search(r'const ActivityTypeMap ' + name + r'\{(.*?)\n\};', primary, re.S).group(1)
    return re.findall(r'ActivityType::(\w+),\s*"(\w+)"', body)

cpu_pairs, cuda_pairs = group('kCpuTypes'), group('kCudaTypes')
require(all(enum == token for enum, token in cpu_pairs + cuda_pairs), 'Native group tokens are exact uppercase enums')
cpu_names, cuda_names = [v for _, v in cpu_pairs], [v for _, v in cuda_pairs]
assignments = {}
for node in ast.parse(worker1).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ('CPU_ACTIVITIES', 'CUDA_ACTIVITIES'):
            assignments[node.targets[0].id] = ast.literal_eval(node.value)
old_cpu, old_cuda = assignments['CPU_ACTIVITIES'], assignments['CUDA_ACTIVITIES']
header_map = dict(re.findall(r'\{"(\w+)", ActivityType::(\w+)\}', header))
mapping = [
    dict(original=name, native_enum=header_map[name],
         CPU_member=header_map[name] in cpu_names, CUDA_member=header_map[name] in cuda_names)
    for name in old_cpu + old_cuda
]
corrected_cpu = ['USER_ANNOTATION', 'EXTERNAL_CORRELATION']
corrected_cuda = ['CONCURRENT_KERNEL', 'GPU_MEMCPY', 'GPU_MEMSET', 'CUDA_RUNTIME',
                  'CUDA_DRIVER', 'GPU_USER_ANNOTATION', 'OVERHEAD']
require(set(corrected_cpu) <= set(cpu_names) and set(corrected_cuda) <= set(cuda_names), 'Full corrected native groups are members')
require('CUDA_SYNC' not in cuda_names and 'CUDA_EVENT' not in cuda_names, 'Explicit unsupported CUDA filter members')
require('enable_cuda_sync_events: bool' in api
    and 'config.enable_cuda_sync_events || get_cuda_sync_enabled()' in primary
    and 'k_activities.insert(libkineto::ActivityType::CUDA_SYNC)' in primary, 'Separate sync flag API and native source')
require('activity_filter=self.activity_filters' in autograd
    and 'activity_filters[key] = set(val)' in profiler, 'Installed Python forwards exact activity names')
require("combined_sparse_calibration" in worker2
    and "e.get('cat')=='user_annotation'" in worker2
    and "e.get('cat')=='gpu_user_annotation'" in worker2, 'Calibration annotation/correlation guards preserved')

import torch
require(str(torch.__version__) == '2.13.0+cu130' and torch.version.git_version == COMMIT, 'Actual imported installed backend identity')
require(Path(torch.__file__).resolve() == (TORCH / '__init__.py').resolve(), 'Exact benchmark Torch provider')
# The high-level wrapper's optional CUDA-graphs metadata import is irrelevant
# to CPU activity-filter parsing. Omit it in this private CPU process so no
# CUDA Python API is queried while actual native parsing remains unchanged.
inductor_metadata_present = hasattr(torch, '_inductor')
if inductor_metadata_present:
    del torch._inductor
blocked_cuda_calls = []
def no_cuda(frame, event, arg):
    if event == 'call' and frame.f_globals.get('__name__', '').startswith('torch.cuda') and frame.f_code.co_name != '<module>':
        blocked_cuda_calls.append(frame.f_code.co_name)
        raise RuntimeError('Forbidden CUDA Python API in CPU-only compatibility probe')
    if event == 'c_call' and getattr(arg, '__name__', '').startswith('_cuda_'):
        blocked_cuda_calls.append(getattr(arg, '__name__'))
        raise RuntimeError('Forbidden native CUDA API in CPU-only compatibility probe')

sys.setprofile(no_cuda)
try:
    cfg = torch._C._profiler._ExperimentalConfig(trace_only=True,
        disable_external_correlation=False, capture_overload_names=False,
        enable_cuda_sync_events=True)
    invalid = None
    try:
        with torch.profiler.profile(activities=[{torch.profiler.ProfilerActivity.CPU: old_cpu}],
                record_shapes=False, profile_memory=False, with_stack=False, with_flops=False,
                with_modules=False, acc_events=False, experimental_config=cfg):
            raise AssertionError('Invalid filter unexpectedly entered profiling body')
    except RuntimeError as exc:
        invalid = dict(type=type(exc).__name__, message=str(exc))
    require(invalid is not None and "Unknown or non-member activity type name: 'user_annotation'" in invalid['message'],
        'Actual original lowercase CPU token rejected: ' + repr(invalid) + '; CUDA blockers: ' + repr(blocked_cuda_calls))

    with tempfile.TemporaryDirectory(prefix='cf-activity-filter-CPU-v1-') as temp:
        trace_path = Path(temp) / 'CPU-only.json'
        with torch.profiler.profile(activities=[{torch.profiler.ProfilerActivity.CPU: corrected_cpu}],
                record_shapes=False, profile_memory=False, with_stack=False, with_flops=False,
                with_modules=False, acc_events=False, experimental_config=cfg) as prof:
            with torch.profiler.record_function('combined_sparse_calibration'):
                sum(range(16))
        prof.export_chrome_trace(str(trace_path))
        require(0 < trace_path.stat().st_size <= FILE_CAP, 'CPU trace oneMiB bound')
        trace_bytes = trace_path.read_bytes()
        trace = json.loads(trace_bytes)
        selected = [e for e in trace['traceEvents']
                    if e.get('name') == 'combined_sparse_calibration']
        require(len(selected) == 1 and selected[0].get('cat') == 'user_annotation'
                and selected[0].get('ph') == 'X', 'Actual producer CPU annotation retained with original Chrome category')
        trace_receipt = dict(bytes=len(trace_bytes), sha256=hashlib.sha256(trace_bytes).hexdigest(),
            selected_annotation_count=len(selected), name=selected[0]['name'], category=selected[0]['cat'],
            phase=selected[0]['ph'], event_count=len(trace['traceEvents']), temporary=True)
    require(not trace_path.exists(), 'Temporary CPU trace removed')
finally:
    sys.setprofile(None)
require(not blocked_cuda_calls, 'No CUDA Python/native API invoked during compatibility contexts')
elapsed = time.perf_counter() - start
require(elapsed <= 30 and logical_bytes <= READ_CAP, 'Declared source/time limits')
result = dict(schema='combined_profile_activity_filter_CPU_compatibility_v1', passed=True,
    source_review_passed=True, verified_utc=datetime.now(timezone.utc).isoformat(),
    gates=dict(cost_frozen_before_CPU_framework_import=True, exact_installed_Torch_identity=True,
        native_filter_primary_map_exact_commit=True, full_original_filter_membership_enumerated=True,
        original_invalid_CPU_filter_reproduced=True, corrected_CPU_group_native_profiler_success=True,
        sync_flag_actual_constructor_and_primary_source_supported=True,
        producer_CPU_annotation_name_and_Chrome_category_preserved=True,
        corrected_CUDA_group_static_membership_supported=True, unsupported_CUDA_event_disclosed=True,
        CPU_trace_bounded_temporary_cleaned=True, no_explicit_CUDA_APIs_requested_GPU_work_or_training=True),
    blockers=[], old_CPU=old_cpu, old_CUDA=old_cuda, corrected_CPU=corrected_cpu,
    corrected_CUDA_static=corrected_cuda, per_token_map=mapping, supported_CPU_names=cpu_names,
    supported_CUDA_names=cuda_names, invalid_filter_result=invalid,
    actual_ExperimentalConfig=dict(trace_only=True, disable_external_correlation=False,
        capture_overload_names=False, enable_cuda_sync_events=True),
    trace=trace_receipt, source_pins=pins, official_primary_source=primary_pin,
    CUDA_filter_validation='Exact-commit C++ group membership only; no active CUDA group/native CUDA parser branch executed.',
    CPU_fixture_isolation=dict(optional_inductor_CUDA_graph_metadata_branch_skipped=inductor_metadata_present,
        native_activity_parser_unchanged=True, CPU_activities_explicit=True,
        prior_attempt='Strict CUDA-call monitor stopped a wrapper path before expected invalid-enum result; no trace or permitted CUDA call.'),
    CUDA_SYNC='Not a named filter member; separate enable_cuda_sync_events=True constructor accepted and native source adds sync activity when CUDA is active.',
    CUDA_EVENT='Not a named filter member in installed backend. Separate device CUDA_EVENT activity is unsupported/not collected by this proposed filter; runtime/driver event API calls remain selected. No host-duration-to-device inference.',
    qualification='CPU compatibility PASS only. Actual CUDA capture and source correlation remain held pending mandatory tiny GPU calibration; performance, fit and quality unqualified.',
    resources=dict(CPU=45, CUDA_VISIBLE_DEVICES='', math_threads=1, wall_seconds=elapsed,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_and_metadata_logical_bytes=logical_bytes, source_and_metadata_cap=READ_CAP,
        generated_CPU_trace_bytes=trace_receipt['bytes'], trace_cap=FILE_CAP,
        native_profiler_contexts=2, temp_trace_retained=False, RAM_limit=4*2**30),
    GPU_calls='Native exporter device-property queries are not intercepted by the Python guard; zero cannot be claimed',
    native_CUDA_device_query_count='Unknown; this exporter may query device properties even for CPU-only traces',
    requested_CUDA_kernels=0, requested_CUDA_tensors=0, requested_CUDA_contexts=0,
    explicit_CUDA_API_calls=0, blocked_CUDA_attempts=blocked_cuda_calls,
    actual_runtime_trace_bytes=0, model_tensor_payload_bytes=0, source_archive_bytes=0,
    training_runs=0, queue_mutations=0)
print(json.dumps(result, sort_keys=True))

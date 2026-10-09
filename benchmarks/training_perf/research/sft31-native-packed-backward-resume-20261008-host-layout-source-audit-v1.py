"""Source-only cost and ownership audit of immutable native CPU-layout files."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU source audit110s')))
signal.alarm(110)
began = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
sources = {}


def sha(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    sources[str(path)] = digest
    return digest


def read(path):
    assert Path(path).stat().st_size < 9 * 1024**2
    sha(path)
    return json.loads(Path(path).read_text())


native_path = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
queue_path = ROOT / 'benchmarks/training_perf/gpu_queue.py'
assert sha(native_path) == '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
sha(queue_path)
native, queue = native_path.read_text(), queue_path.read_text()
assert 'layouts = (q_cpu.t().contiguous(), s_cpu.t().contiguous())' in native
assert 'sum(group_processes(process.pid).values()) > job["max_ram_gib"] * 2**30' in queue
trace_path = HERE / (PREFIX + 'trace-components-result-v1.json')
assert sha(trace_path) == 'd3ca448300ba16a1cd47f4ad17bfc728cea6a296a9493bb040d9c6689eb11d5c'
trace = read(trace_path)
handoff_path = HERE / (PREFIX + 'actual-v6-readout-handoff-v1.json')
assert sha(handoff_path) == '2926696c5fabb236dee090b16b0dce6a48a12b446a40d63c0c7b9aad7540e84b'
read(handoff_path)
prior_owner_path = HERE / 'sft31-frozen-dense-metadata-owner-source-decision-v1.json'
sha(prior_owner_path)
weight_path = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
with weight_path.open('rb') as stream:
    size = struct.unpack('<Q', stream.read(8))[0]
    assert size < 2 * 1024**2
    raw = stream.read(size)
assert hashlib.sha256(raw).hexdigest() == '0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd'
header = json.loads(raw)
groups = []
unique_source_bytes = 0
layers = []
for layer in range(60):
    stem = 'model.language_model.layers.' + str(layer) + '.'
    qkv = [stem + 'self_attn.' + p for p in ('q_proj', 'k_proj', 'v_proj')]
    if qkv[2] + '.weight_packed' not in header:
        qkv[2] = qkv[1]
    names = [qkv, [stem + 'self_attn.o_proj'],
             [stem + 'mlp.gate_proj', stem + 'mlp.up_proj'], [stem + 'mlp.down_proj']]
    subtotal = 0
    for stems in names:
        n = sum(header[s + '.weight_packed']['shape'][0] for s in stems)
        k = header[stems[0] + '.weight_packed']['shape'][1] * 8
        for s in stems:
            q, scale = header[s + '.weight_packed'], header[s + '.weight_scale']
            assert q['dtype'] == 'I32' and scale['dtype'] == 'BF16'
            assert scale['shape'] == [q['shape'][0], k // 32]
        payload = n * k * 9 // 16
        subtotal += payload
        unique = sum(header[s + suffix]['data_offsets'][1] - header[s + suffix]['data_offsets'][0]
                     for s in set(stems) for suffix in ('.weight_packed', '.weight_scale'))
        unique_source_bytes += unique
        groups.append({'layer': layer, 'group_stems': stems, 'group_shape': [n, k],
                       'native_q_layout': {'dtype': 'I32', 'shape': [k // 8, n]},
                       'native_scale_layout': {'dtype': 'BF16', 'shape': [k // 32, n]},
                       'payload_bytes': payload, 'source_tensor_read_bytes': unique})
    layers.append(subtotal)
payload = sum(layers)
assert payload == 16535715840 and max(layers) == 306561024 and len(groups) == 240
v6 = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_packed_gpu_retention_retain_resume_20261008_v6/worker'
runtime = [read(v6 / ('packed-retention-rank' + str(r) + '.json')) for r in range(6)]
rank_rss = [r['peak_RSS_bytes'] for r in runtime]
all_rss = sum(rank_rss)
full_projection = all_rss + 6 * payload
layer_projection = all_rss + 6 * max(layers)
largest = max(g['payload_bytes'] for g in groups)
disk = os.statvfs(HERE)
meminfo = {p[0].rstrip(':'): int(p[1]) * 1024 for l in Path('/proc/meminfo').read_text().splitlines()
           if len(p := l.split()) == 3 and p[2] == 'kB'
           and p[0].rstrip(':') in ('MemTotal', 'MemAvailable', 'Cached', 'Shmem', 'SReclaimable')}
result = {
    'schema': 'sft31_native_CPU_layout_shared_mmap_source_cost_audit_v1',
    'status': 'SOURCE_ONLY_NO_IMPLEMENTATION_OR_GPU_ADMISSION',
    'decision': 'After the already-ready hot7 screen, investigate immutable original CPU input-layout precomputation with one mapped layer per rank. Do not keep the full derived layout mapped in every rank under the current RSS-sum enforcement.',
    'measured_reason': {
        'trace': {'path': str(trace_path), 'sha256': sources[str(trace_path)]},
        'retained_rank2_profiled_gateup_and_down_contiguous_inclusive_seconds': 11.919642429,
        'retained_all_contiguous_inclusive_seconds': 18.304958655,
        'GPU_repack_seconds_476_calls': 0.066669211,
        'scope': 'CPU inclusive operator latency contains scheduling and overlap; these are measured opportunity indicators, not additive exposed critical-path savings or guaranteed full-update speedup.'},
    'mathematical_contract': {
        'unchanged': 'Identical immutable original checkpoint group stems/order/duplicate K-for-V, int32 q and BF16 scales after the current CPU cat+transpose+contiguous. Preserve native pageable H2D, original Marlin repack and original native GEMM/BF16 dense backward.',
        'proposed_cache': 'Generate each exact original native CPU group layout once; publish read-only derived safetensors and an immutable per-group content/shape/stride/checkpoint/source manifest. Map at most the current layer, discard all old CPU views and owners at the existing CPU layer boundary.',
        'precision_or_arithmetic_change': False,
        'old_GPU_layout_or_W4_gI_failures_waived': False},
    'derived_data': {'groups': 240, 'layers': 60, 'payload_bytes': payload,
                     'payload_GiB': payload / 2**30, 'unique_original_source_tensors_read_bytes': unique_source_bytes,
                     'one_layer_max_bytes': max(layers), 'largest_group_bytes': largest,
                     'group_geometry': groups, 'per_layer_bytes': layers},
    'RAM_accounting': {
        'current_queue_measure': 'Sum of all process-group RSS; shared file mappings count in each rank. Physical sharing is not permission to replace the current208GiB gate with PSS.',
        'exact_queue_condition': 'sum(group_processes(process.pid).values()) > job["max_ram_gib"] * 2**30',
        'actual_retained_per_rank_peak_RSS_bytes': rank_rss,
        'sum_nonconcurrent_per_rank_peaks_bytes': all_rss,
        'full_map_added_RSS_sum_bytes': 6 * payload,
        'conservative_full_map_projection_bytes': full_projection,
        'conservative_full_map_projection_GiB': full_projection / 2**30,
        'projection_exceeds208GiB': full_projection > 208 * 2**30,
        'one_layer_added_RSS_sum_upper_bytes': 6 * max(layers),
        'conservative_one_layer_projection_GiB': layer_projection / 2**30,
        'projection_limit': 'Per-rank peak RSS timestamps are not simultaneous and launcher overhead remains. This is a conservative planning screen; require future actual queue group RSS and all-rank allocator gates.',
        'physical_unique_derived_page_cache_max_bytes': payload,
        'physical_limit': 'File-backed derived pages add physical page-cache residency independently of process RSS accounting; existing checkpoint/dense/activation owners and MemAvailable must remain inside the declared host envelope. No measured PSS or total physical-memory saving claim.',
        'one_group_build_three_payloads_upper_bytes': 3 * largest,
        'build_limit': 'Three-payload planning envelope covers original source views, cat outputs and transposed layouts; Torch runtime and safetensors writer staging are additional. Declare an actual bounded build RSS cap before implementation.',
        'current_meminfo_bytes_planning_only': meminfo},
    'ownership_and_lifecycle': [
        'Use readonly per-layer safetensors mapping owners; preserve owners until all native CPU cache views are released. Do not close mmap objects while live tensor views or outstanding transfers refer to storage.',
        'Key every data record by original checkpoint stat/header/content provenance, native source SHA, group stem tuple including duplicates, group geometry, dtype/shape/stride and exact payload hashes.',
        'Layer-only mappings follow the existing CPU input cache lifetime independently of GPU norm releases. No full-model persistent Python tensor list or CPU prepared mirror.',
        'Failure and normal exit restore the original native CPU input-layout method, clear views/owners, and prove no mapping crosses the declared boundary.',
        'All six ranks may share the same readonly derived file pages physically; source hashes and content pins are immutable throughout a live worker.'],
    'storage_and_build_cost': {
        'derived_payload_write_bytes': payload, 'maximum_one_group_temporary_bytes': largest,
        'available_filesystem_bytes_snapshot': disk.f_bavail * disk.f_frsize,
        'build_plan': 'A future CPU build streams original group source tensors and writes each derived group once, outside any exclusive GPU timing comparison. No full23GB checksum or full weight load has been performed here.',
        'elapsed_or_disk_bandwidth_prediction': None,
        'queue_archive_if_all_data_is_source_bytes_per_job': payload,
        'two_job_archive_extra_bytes': 2 * payload,
        'archive_decision_required': 'Current strict source closure archives every pinned source. Either budget and retain full derived data archives, or explicitly version a derived-data content/archival policy analogous to the existing immutable model-data contract. Do not silently omit cache files from declared closure.',
        'shared_contention': 'Record CPU/storage/page-cache effects and complete the offline build before controlled GPU timing; account for any disk streams during mapped-layer faults.'},
    'next_evidence_before_full_training': [
        'Explicit future CPU build cost, RAM/disk reservation and immutable derived-data archival policy.',
        'Once generated, compare every240 q/scales layout payload to the current native CPU routine with exact shape/stride/dtype/order and byte witnesses.',
        'Targeted mapping boundary, outstanding-view, immutable-data and exception-cleanup checks; reuse existing native operation and BF16 incoming-gradient references because arithmetic is unchanged.',
        'One short actual original-layout versus mapped-layout preparation screen on retained representative group shapes. Stop a clearly slower policy before a full-model job.',
        'Only if promising, prepare a separately costed exclusive full-model pair with unchanged objective, all-rank memory/RSS enforcement and full training state captures.'],
    'checkpoint_header': {'path': str(weight_path), 'header_bytes': size,
                          'header_sha256': hashlib.sha256(raw).hexdigest(),
                          'checkpoint_bytes': weight_path.stat().st_size, 'full_weights_read': False},
    'source_sha256': sources, 'training_quality_qualified': False, 'automatic_promotion': False,
    'hardware_limit_claim': False,
}
sha(__file__)
rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
assert rss <= 300 * 1024**2
result['resources'] = {'CPU': 47, 'threads': 1, 'AS_cap_bytes': 1024**3, 'actual_VmHWM_bytes': rss,
                       'seconds': time.monotonic() - began, 'framework_imports': 0, 'GPU_calls': 0,
                       'new_cache_build_or_mapping': False}
destination = HERE / (PREFIX + 'host-layout-source-audit-result-v1.json')
with destination.open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'result': str(destination), 'sha256': sha(destination), 'status': result['status'],
                  'payload_bytes': payload, 'source_tensor_bytes': unique_source_bytes,
                  'full_map_RSS_sum_projection_GiB': full_projection / 2**30,
                  'one_layer_RSS_sum_projection_GiB': layer_projection / 2**30,
                  'resources': result['resources']}))

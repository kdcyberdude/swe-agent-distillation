"""One ROOT-owned GPU5 B4/GPUKV4/B4 pair per shape; default CPU dry."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType
import traceback

import V8_eight_stream_fixed_six_calibration_v3 as ownership

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
IDENT = 'V8GPUKV5090V1'
UNIT = 'grpo-lab-v8gpukv5090v1.service'
OUT = LAB / 'experiments' / IDENT
GIB = 2**30
UUIDS = (ownership.UUIDS[5],)
PORT = None
CASES, LABELS = ownership.CASES, ownership.LABELS
ORDER = ('four_before', 'GPU_KV_four', 'four_after')
CONTRACT = {**ownership.CONTRACT, 'order': list(ORDER), 'timed_calls_per_case': 3,
    'CPU_Gloo_barriers_excluded_from_speed_timers': False, 'distributed_process_group': False,
    'untimed_profile_calls_per_case_per_mode': 0, 'physical_GPU': 5,
    'candidate': 'gemma_V8_four_stream_GPU_KV_accum_component_v1',
    'input_scope': 'Same asymmetric seeded BF16 Q/K/V/upstream and original V3rank5 saved hashes; no model.',
    'KV_add_order': 'original FIFO FP32 add traversal on one CUDA drain stream',
    'final_KV_CPU_copies_per_candidate_backward': 2, 'allocator_backend': 'native'}
RESOURCE = {'physical_gpu_indices': [5], 'gpu_uuids': list(UUIDS), 'ports': [], 'cpu_threads': 2,
    'host_ram_peak_gib_estimate': 6, 'host_ram_reserve_gib': 2,
    'per_gpu_peak_vram_gib_estimate': 9, 'per_gpu_peak_vram_gib_estimate_by_index': [9],
    'per_gpu_reserve_gib': 2, 'timeout_seconds': 300, 'timeout_stop_seconds': 90,
    'docker_slots': 0, 'disk_output_quota_gib': 8, 'disk_free_min_gib': 32}
LEAF_PACKET = LAB / 'reports/V8_four_stream_GPU_KV_accum_component_v1_CPU_candidate.json'
LEAF_PACKET_SHA = '5e6cb1fe4594b5755a157317a502ebcca90688912bf4e0b66af3d7cdde0f1531'
LEAF_REVIEW = LAB / 'reports/V8_four_stream_GPU_KV_accum_component_v1_independent_source_review.json'
LEAF_REVIEW_SHA = '558da4ac3ee25cf6404d6abd602fcbdd8b967b6dc7630a6689467dbbfdbbbe01'
V3_CLOSED = LAB / 'experiments/V8EIGHTSTREAMSIX8767V3/root_actual_component_closed_v1.json'
V3_CLOSED_SHA = 'd7feb18e483ab49fb8fba530e89deaf29b5a69daec08716f8da9d6ed92045118'
BOOTSTRAP = LAB / 'inventory/hardware.json'
STATE = LAB / 'orchestration/state.json'
require, digest, stamp, new_json, shapes = (getattr(ownership, n) for n in ('require', 'digest', 'stamp', 'new_json', 'shapes'))


def source_controls():
    require(digest(LEAF_PACKET) == LEAF_PACKET_SHA and digest(LEAF_REVIEW) == LEAF_REVIEW_SHA,
        'Frozen leaf packet and independent new-logic review required')
    packet, review = (json.loads(p.read_text()) for p in (LEAF_PACKET, LEAF_REVIEW))
    require(review['kind'] == 'V8_four_stream_GPU_KV_accum_component_v1_independent_source_review'
        and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == {'path': str(LEAF_PACKET), 'sha256': LEAF_PACKET_SHA},
        'Exact reviewed leaf source map required')
    require(digest(V3_CLOSED) == V3_CLOSED_SHA, 'Closed original V3 controls required')
    closed = json.loads(V3_CLOSED.read_text()); link = closed['ranks'][5]
    require(closed['status'] == 'pass' and digest(link['path']) == link['sha256'], 'Original rank5 control changed')
    control = json.loads(Path(link['path']).read_text())
    require(control['rank'] == control['physical_index'] == 5 and control['GPU_uuid'] == UUIDS[0]
        and control['strict_component_pass'], 'Exact original GPU5 control required')
    gpu = json.loads(BOOTSTRAP.read_text())['gpus'][5]
    require(gpu['index'] == 5 and gpu['uuid'] == UUIDS[0] and gpu['name'] == 'NVIDIA GeForce RTX 5090'
        and gpu['pci_bus_id'] == '00000000:E1:00.0', 'Bootstrap physicalGPU5 UUID/PCI/name differs')
    return control


_memory_code = ownership.memory_snapshot.__code__.replace(co_consts=tuple(
    8 if v == 64 else 6 if v == 48 else 'Whole-owner6GiB peak /8GiB hard cap required'
    if v == 'Whole-owner diagnostic48GiB peak /64GiB hard cap required' else v
    for v in ownership.memory_snapshot.__code__.co_consts))
memory_snapshot = FunctionType(_memory_code, globals(), argdefs=ownership.memory_snapshot.__defaults__)
_gate_code = ownership.execution_gate.__code__.replace(co_consts=tuple(
    {'0,1,2,3,4,5': '5', 'Exactly physical GPUs0..5 required': 'Exactly physical GPU5 visible as ordinal0 required'}.get(v, v)
    if isinstance(v, str) else v for v in ownership.execution_gate.__code__.co_consts))
_base_gate = FunctionType(_gate_code, globals(), argdefs=ownership.execution_gate.__defaults__)
wait_for_owner = FunctionType(ownership.wait_for_owner.__code__, globals(), argdefs=ownership.wait_for_owner.__defaults__)


def execution_gate(output, owner_path, manifest_path, rank=None):
    require(rank is None and 'torch' not in sys.modules, 'One direct ROOT process before Torch required')
    require(os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'backend:native'
        and os.environ.get('PYTORCH_ALLOC_CONF') == 'backend:native', 'Explicit original native allocator required')
    manifest, owner = _base_gate(output, owner_path, manifest_path)
    source_controls()
    rows = [r for r in json.loads(STATE.read_text())['active_lab_jobs'] if r.get('id') == IDENT]
    request = manifest['resource_request']
    require(len(rows) == 1 and rows[0]['unit'] == UNIT and rows[0]['main_pid_at_launch'] == str(owner['main_pid'])
        and all(rows[0][key] == request[key] for key in ('gpu_uuids', 'ports', 'cpu_threads',
            'host_ram_peak_gib_estimate', 'host_ram_reserve_gib', 'docker_slots', 'timeout_seconds')),
        'Exact active GPU5 lease row required before Torch')
    return manifest, owner


def candidate_readout(backend, calls, closed=False):
    row, scope = backend.backward_readout(), backend.scope_readout()
    require(row['mode'] == 'four_stable_streams_GPU_KV_original_inner_calls'
        and row['calls'] == row['drained_calls'] == calls and row['max_pending_calls'] == 4
        and row['original_FP32_add_traversal_order'] and not row['original_CPU_add_order']
        and row['KV_CPU_copies'] == 2 and row['KV_accumulation_device'] == 'cuda', 'Exact GPU KV traversal required')
    require(scope['inner_calls'] == scope['drained_calls'] and len(set(scope['stream_handles'])) == 4
        and scope['drain_stream_handle'] not in scope['stream_handles']
        and scope['closed'] == scope['state_cleared'] == closed
        and (not closed or scope['all_streams_fenced'] and scope['drain_stream_fenced']
            and all(scope['fenced_streams'])), 'All four compute streams and drain scope must close')
    return {'backward': row, 'scope': scope}


def run_component(manifest, owner, manifest_path):
    import torch
    import kv_accumulator8767_BCB_component_v1 as helpers
    import gemma_V8_four_stable_streams_component_v1 as four
    import gemma_V8_four_stream_GPU_KV_accum_component_v1 as candidate
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from safetensors.torch import save_file
    require(torch.cuda.device_count() == 1, 'Only physical5 visible as CUDA0 required')
    require(torch.cuda.memory.get_allocator_backend() == 'native', 'Original native allocator required after import')
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    identity = ownership.verify_physical_rank(5, torch.cuda.get_device_properties(0))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    control = source_controls()
    metadata = {'rank': 0, 'physical_index': 5, 'GPU_uuid': identity['uuid'], **identity,
        'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'main_pid': owner['main_pid'], 'main_start_ticks': owner['main_start_ticks'],
        'invocation_id': owner['invocation_id'], 'manifest_sha256': digest(manifest_path),
        'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0, 'full_model_loaded': False,
        'allocator_backend': torch.cuda.memory.get_allocator_backend(),
        'PYTORCH_CUDA_ALLOC_CONF': os.environ['PYTORCH_CUDA_ALLOC_CONF'],
        'PYTORCH_ALLOC_CONF': os.environ['PYTORCH_ALLOC_CONF']}
    new_json(OUT / 'rank-0-started.json', metadata)
    cases = {}
    try:
        with four.stream_scope(device), candidate.stream_scope(device, enabled=True), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for name, case in CASES.items():
                directory = OUT / name; directory.mkdir()
                warm, warm_dy = helpers.previous.inputs({**case, 'length': 33}, 32100)
                for backend in (four, candidate):
                    values, timing = helpers.measured(backend, {**case, 'length': 33}, warm, warm_dy, device)
                    require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 8 * GIB, 'Warm8GiB cap exceeded')
                    del values, timing
                del warm, warm_dy
                inputs, dy = helpers.previous.inputs(case, 32203)
                hashes = {k: helpers.shared.tensor_sha(v) for k, v in zip(('Q', 'K', 'V', 'upstream'), (*inputs, dy))}
                require(hashes == control['cases'][name]['input_sha256'], 'Exact original V3seeded inputs required')
                saved, runs = {}, {}
                for phase, backend in zip(ORDER, (four, candidate, four)):
                    begin = stamp(); actual, timing = helpers.measured(backend, case, inputs, dy, device); end = stamp()
                    require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 8 * GIB, 'Timed8GiB cap exceeded')
                    saved[phase] = {label: v.detach().cpu().contiguous() for label, v in zip(LABELS, actual)}
                    del actual
                    require(all(v.dtype == torch.bfloat16 and list(v.shape) == shapes(case)[label]
                        and torch.isfinite(v).all().item() for label, v in saved[phase].items()), 'Full finite BF16 geometry required')
                    actual_hashes = {label: helpers.shared.tensor_sha(v) for label, v in saved[phase].items()}
                    raw = directory / (phase + '.safetensors'); save_file(saved[phase], str(raw))
                    state = candidate_readout(candidate, 72) if backend is candidate else ownership.check_streams(four, 4, 72)
                    runs[phase] = {'start': begin, 'end': end, 'timing': timing, 'streams': state,
                        'tensor_sha256': actual_hashes, 'raw_tensors': {'path': str(raw), 'sha256': digest(raw)},
                        'saved_V3_hashes_exact': actual_hashes == control['cases'][name]['runs']['four_after']['tensor_sha256'],
                        'within_original4GiB_gate': max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * GIB,
                        'actual_owned_memory': memory_snapshot(owner)}
                    new_json(directory / (phase + '-phase.json'), runs[phase])
                checks = {phase: {label: helpers.byte_compare(saved['four_before'][label], saved[phase][label])
                    for label in LABELS} for phase in ('GPU_KV_four', 'four_after')}
                new_json(directory / 'comparison-before-refusal.json', {'checks': checks,
                    'saved_V3_hashes_exact': {phase: runs[phase]['saved_V3_hashes_exact'] for phase in ORDER}})
                require(all(runs[phase]['saved_V3_hashes_exact'] for phase in ORDER),
                    'Raw output differs from saved original V3GPU5 control')
                require(all(v['exact_equal'] and v['raw_bytes_exact'] for pair in checks.values() for v in pair.values()),
                    'Strict full signed-zero byte comparison failed')
                require(hashes == {k: helpers.shared.tensor_sha(v) for k, v in zip(('Q', 'K', 'V', 'upstream'), (*inputs, dy))},
                    'Seeded inputs mutated')
                cases[name] = {'case': case, 'input_sha256': hashes, 'runs': runs, 'checks': checks,
                    'all_saved_V3_hashes_exact': True, 'strict_component_pass': True,
                    'source_shape_byte_model_not_measured_traffic':
                        json.loads(LEAF_PACKET.read_text())['logical_transfer_and_memory_model'][name]}
                new_json(directory / 'result.json', cases[name]); del saved, inputs, dy
                gc.collect(); torch.cuda.synchronize(device); torch.cuda.empty_cache()
        scopes = {'four': ownership.check_streams(four, 4, 72, closed=True),
            'GPU_KV_four': candidate_readout(candidate, 72, closed=True)}
        require(scopes['four']['scope']['inner_calls'] == 304 and scopes['GPU_KV_four']['scope']['inner_calls'] == 160,
            'Exactly warm33 plus B/C/B8767 each global/local required')
        result = {**metadata, 'kind': 'V8_GPU_KV_5090_component_result_v1', 'cases': cases,
            'closed_stream_scopes': scopes, 'strict_component_pass': True, 'full_model_promotion_or_32k_qualification': False,
            'actual_owned_memory': memory_snapshot(owner), 'completed': stamp()}
        new_json(OUT / 'rank-0.json', result)
        return result
    except BaseException:
        new_json(OUT / 'rank-0-failed.json', {**metadata, 'traceback': traceback.format_exc(), 'failed': stamp()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path); parser.add_argument('--owner', type=Path); parser.add_argument('--manifest', type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        result = {'kind': 'V8_GPU_KV_5090_CPU_plan_v1', 'id': IDENT, 'unit': UNIT,
            'contract': CONTRACT, 'resource_request': RESOURCE, 'runtime_admission': False}
        print(json.dumps(result)); return result
    require(args.output == OUT and args.owner == OUT / 'parent_owned_v1.json' and args.manifest == OUT / 'manifest.json',
        'Exact fixed GPU5 paths required')
    wait_for_owner(args.output, args.owner)
    manifest, owner = execution_gate(args.output, args.owner, args.manifest)
    result = run_component(manifest, owner, args.manifest)
    new_json(OUT / 'result.json', result)
    require(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= 8 * GIB, 'Whole artifact8GiB quota exceeded')
    return result


if __name__ == '__main__':
    main()

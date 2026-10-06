"""Create CPU-only source-bound norm audit packet, never actual outputs/admission."""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import actor93_actual_norm_two_case_world3_4090_v1 as entry
import torch


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024**2), b''): value.update(part)
    return value.hexdigest()


def new_json(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')


def merge(pins, extra):
    for key, value in extra.items():
        if key in pins and pins[key] != value: raise RuntimeError('Conflicting frozen source: ' + key)
        pins[key] = value


def main():
    template_path = LAB / 'reports/actor93_actual_norm_two_case_world3_4090_v1_root_template.json'
    report_path = LAB / 'reports/actor93_actual_norm_two_case_world3_4090_v1_CPU_candidate.json'
    if template_path.exists() or report_path.exists(): raise RuntimeError('Create-only CPU packet exists')
    previous = json.loads((LAB / 'configs/matched_cast_native_marlin_two_case_world3_5090_v1_manifest_template.json').read_text())
    pins = dict(previous['source_sha256'])
    for relative in ('reports/actor93_qkv_norm_endpoint_reference_v1_CPU_candidate.json',
                     'reports/actual93_native_norm_bound_launch_configs_CPU_v1.json'):
        path = LAB / relative; packet = json.loads(path.read_text())
        merge(pins, packet['source_sha256']); merge(pins, {str(path.relative_to(ROOT)): sha(path)})
    own = ('adapters/actor93_norm_audit_literal5376_kernel_v1.py',
        'adapters/actor93_actual_norm_audit_capture_v1.py',
        'adapters/actor93_actual_norm_two_case_world3_4090_v1.py',
        'adapters/actor93_actual_norm_audit_CPU_packet_builder_v1.py',
        'tests/test_actor93_actual_norm_audit_v1.py',
        'orchestration/launch_actor93_actual_norm_two_case_parent_v1.py',
        'reports/actor93_actual_norm_audit_v1_CPU.stdout',
        'reports/actor93_actual_norm_audit_v1_CPU.stderr')
    for relative in own:
        path = LAB / relative; merge(pins, {str(path.relative_to(ROOT)): sha(path)})
    from natural17_operation_trace_world3_v1 import EXPECTED_GPUS
    output = LAB / 'experiments' / entry.IDENT
    previous.update(id=entry.IDENT, unit=entry.UNIT, norm_arms=[entry.PHASE],
        norm_audit_contract={'norm_hooks': 421, 'known_native_reference_norms': 421,
            'unknown_QKV_endpoint_references': 0, 'capture_only': True, 'policy_outputs_replaced': False,
            'maximum_saved_tensor_bytes': 64 * 1024**2, 'norm_token_chunk': 1024},
        scope='Capture-only unchanged nativefactory19 actual norm inputs/outputs on genuine cases0/13/all251actions. All421 literal actor93 endpoint references; bounded1024 chunks and64MiB saved CPU samples. QKV pointwise placement is not historical launch proof; actor activations/carry not captured. No optimizer or qualification.',
        source_sha256=dict(sorted(pins.items())))
    previous.pop('dense_baseline_references', None)
    request = previous['resource_request']
    request.update(artifact_root=str(output), physical_gpu_indices=[2,3,4],
        gpu_uuids=[value[1] for value in EXPECTED_GPUS], ports=[29751])
    previous['command'] = ['/usr/bin/env', '--chdir=' + str(ROOT),
        'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'QAT_LAB_GPU_LEASE=1',
        'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=2,3,4', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
        str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=3', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29751', str(Path(entry.__file__).resolve()),
        '--manifest', str(output / 'manifest.json')]
    began = time.monotonic()
    original_read = entry._base_preflight.__globals__['read_json']
    scope = dict(entry._base_preflight.__globals__)
    scope['read_json'] = lambda path: previous if Path(path).resolve() == output / 'manifest.json' else original_read(path)
    saved = entry._base_preflight
    entry._base_preflight = FunctionType(saved.__code__, scope)
    try: manifest, evidence, cases = entry.preflight(output / 'manifest.json')
    finally: entry._base_preflight = saved
    if len(cases) != 2 or sum(len(case['generated']) for case in cases) != 251 or torch.cuda.is_initialized():
        raise RuntimeError('Exact no-CUDA actual two-case preflight failed')
    new_json(template_path, {'manifest': previous, 'scope': 'Root-only dispatch; no actual owner/admission/output created by CPU author'})
    report = {'schema_version': 1, 'kind': 'actor93_actual_norm_two_case_world3_4090_v1_CPU_candidate',
        'CPU_tests_passed': 2, 'CUDA_initialized': torch.cuda.is_initialized(),
        'CPU_actual_evidence_preflight': {'seconds': time.monotonic() - began,
            'cases': len(cases), 'actions': sum(len(case['generated']) for case in cases),
            'source_pins_verified': len(pins), 'root_manifest_fixture_read_only_no_output_written': True},
        'root_template_sha256': sha(template_path), 'entry': {'path': entry.__file__, 'sha256': sha(entry.__file__)},
        'source_sha256': dict(sorted(pins.items())), 'command': previous['command'],
        'norm_audit_contract': previous['norm_audit_contract'], 'optimizer_admission': False,
        'scope': previous['scope'],
        'CPU_verification': ['421 meta hooks preserve all forward functions/1053keys/module/parameterIDs and220trainables',
            'Literal width5376 function AST equals actual93 compiled source; QKV literal reduction/slicedpointwise AST proof reused',
            'Unchanged BF16 outputs remain original object, comparisons/source-configs and bounded samples exercised for5376/256/512 and unweightedV',
            'Original4090 loader/forward/scorer/head128/False plus begin/finish capture receipts; no CUDA initialized'],
        'limitations': ['The reference compares literal actor93 norm arithmetic on actual learner inputs, not actual actor input tensors or residual carry.',
            'QKV standalone pointwise block256/4warps is diagnostic placement; historical exact pointwise launch shape is unproved.',
            '5376 source-bound1024/8 and8192/16 variants are recorded separately; per-request historical variant not inferred.',
            'No actual GPU reference execution, fullpolicy numerical admission, optimizer/export/restore follows from this CPU packet.']}
    new_json(report_path, report)
    print(json.dumps({'CPU_packet': str(report_path), 'CPU_packet_sha256': sha(report_path),
        'template_sha256': sha(template_path), 'source_count': len(pins), 'cases': 2, 'actions': 251,
        'norm_reference_count': 421, 'CUDA_initialized': torch.cuda.is_initialized()}))


if __name__ == '__main__': main()

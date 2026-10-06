"""Create-only CPU freeze; no component run, checkpoint tensor read, or CUDA use."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import actor93_marlin_o_projection_component_5090_v1 as candidate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


old_path = candidate.REFERENCE_ROOT / 'manifest.json'
manifest = copy.deepcopy(json.loads(old_path.read_text()))
manifest.update(id=candidate.IDENT, unit=candidate.UNIT,
    measurement='Same frozen nativeMarlin/denseBF16 component on actual5090; compare row0 outputs against all3 frozen4090 ranks without requiring unknown output equality.',
    review_schedule='Focused author CPU namespace/source/raw-reference checks; unchanged frozen component math and original owner/caps/lease checks reused. Root alone launches.',
    crosshardware_reference={'scope': 'frozen actual 4090 component row0 outputs',
        'unknown_equality_required': False, 'manifest': str(old_path.relative_to(ROOT)),
        'manifest_sha256': digest(old_path), 'ranks': []})
req = manifest['resource_request']
req.update(physical_gpu_indices=[0, 1, 5], gpu_uuids=[row[1] for row in candidate.SELECTED_GPUS],
    ports=[29744], cpu_threads=9, host_ram_peak_gib_estimate=12, host_ram_reserve_gib=4,
    artifact_root=str(candidate.OUT))
for index, value in enumerate(manifest['command']):
    replacements = {'CUDA_VISIBLE_DEVICES=2,3,4': 'CUDA_VISIBLE_DEVICES=0,1,5',
        '--master-port=29741': '--master-port=29744',
        str(LAB / 'adapters/actor93_marlin_o_projection_component_v1.py'):
            str(LAB / 'adapters/actor93_marlin_o_projection_component_5090_v1.py'),
        str(candidate.REFERENCE_ROOT / 'manifest.json'): str(candidate.OUT / 'manifest.json')}
    manifest['command'][index] = replacements.get(value, value)
pins = manifest['source_sha256']
extra = [old_path, Path(candidate.__file__), Path(__file__),
    LAB / 'tests/test_actor93_marlin_o_projection_component_5090_v1.py']
for rank in range(3):
    result = candidate.REFERENCE_ROOT / f'rank_{rank}_result.json'
    rows = candidate.REFERENCE_ROOT / f'rank_{rank}_component_output_rows.pt'
    extra.extend((result, rows))
    manifest['crosshardware_reference']['ranks'].append({'rank': rank,
        'result': str(result.relative_to(ROOT)), 'result_sha256': digest(result),
        'rows': str(rows.relative_to(ROOT)), 'rows_sha256': digest(rows)})
for path in extra:
    pins[str(path.relative_to(ROOT))] = digest(path)
for relative, sha in pins.items():
    if digest(ROOT / relative) != sha:
        raise RuntimeError('Frozen source/raw pin changed: ' + relative)
template = LAB / 'reports/actor93_marlin_o_projection_component_5090_v1_root_template.json'
publish(template, {'kind': 'actor93_marlin_o_projection_component_5090_v1_root_template',
    'actual_actions_performed': False, 'manifest': manifest,
    'root_execution': 'Root only: fresh output/manifest/admission/actual owner and finite original lease; run exact command under exact new unit/caps. No GPU/compiler/model/service action performed by author.'})
started = time.monotonic()
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(LAB / 'adapters'),
    'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}
test_path = LAB / 'tests/test_actor93_marlin_o_projection_component_5090_v1.py'
completed = subprocess.run([sys.executable, str(test_path), '-v'], env=env,
    text=True, capture_output=True, check=False)
if completed.returncode:
    raise RuntimeError(completed.stdout + completed.stderr)
packet = LAB / 'reports/actor93_marlin_o_projection_component_5090_v1_CPU_candidate.json'
publish(packet, {'kind': 'actor93_marlin_o_projection_component_5090_v1_CPU_candidate',
    'status': 'CPU_frozen_root_only_actual_component_pending',
    'actual_gpu_actions_performed': False, 'actual_checkpoint_tensor_reads': False,
    'full_model_loaded': False, 'optimizer_steps': 0, 'policy_numerical_qualified': False,
    'new_entry': str(Path(candidate.__file__).relative_to(ROOT)),
    'root_template': str(template.relative_to(ROOT)), 'root_template_sha256': digest(template),
    'source_sha256': pins, 'verified_pin_count': len(pins),
    'private_bindings': {'exact_original_bytecode_helpers': ['load_component',
        'prepare_native', 'compare', 'tensor_sha', 'require', 'digest', 'read_json'],
        'preflight_constant_rebindings': ['(2,3,4)->(0,1,5)', '29741->29744', 'hardware message'],
        'execution_gate_AST_only': ['visible env string', 'identities.EXPECTED_GPUS[2:5]->SELECTED_GPUS'],
        'run_AST_only': ['hardware message', 'identities.EXPECTED_GPUS[2:5]->SELECTED_GPUS'],
        'shared_modules_mutated': False},
    'cpu_checks': {'passed': 4, 'elapsed_seconds': time.monotonic() - started,
        'command': [sys.executable, str(test_path), '-v'],
        'output': completed.stdout + completed.stderr, 'cuda_visible_devices': ''},
    'resource_request': req, 'measurement_scope': manifest['measurement'],
    'root_launch_requires': ['exact source/template pins', 'fresh manifest/output/owner/admission',
        'original bounded cgroup/caps/lease gate', 'actual UUIDs0/1/5'],
    'crosshardware_unknown_output_equality_required': False,
    'priority': 'one genuine cycle retains priority; one bounded component group only'})
print(json.dumps({'candidate': str(packet.relative_to(ROOT)), 'candidate_sha256': digest(packet),
    'template_sha256': digest(template), 'entry_sha256': digest(Path(candidate.__file__)),
    'CPU_checks_passed': 4, 'verified_pin_count': len(pins)}))

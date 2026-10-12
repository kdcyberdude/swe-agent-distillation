"""Source preparation only; no root authority, source admission or launch issued."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = 'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-'
ORIGINAL = HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
ASSESSMENT = HERE/'e2b-grpo-original-cycle-learner-next-resume-20261011-report-v1.json'


def ref(path):
    raw = path.read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def build():
    assessment = json.loads(ASSESSMENT.read_text())
    original = json.loads(ORIGINAL.read_text())
    opened = {}
    for path, expected in assessment['reviewed_source_pins'].items():
        pin = ref(Path(path))
        if pin['bytes'] != expected['bytes'] or pin['sha256'] != expected['sha256']:
            raise ValueError('Exact named assessment source changed: '+path)
        opened[path] = pin
    for name in ('e2b_owner_snapshot_v2.py', 'e2b_offpolicy_parent_resume_20261008.py', 'e2b_actor_density_v1.py'):
        pin = ref(HERE/name)
        if original['source_sha256'].get(pin['path']) != pin['sha256']:
            raise ValueError('Authorized inherited source changed: '+name)
        opened[pin['path']] = pin
    owned = {name: ref(HERE/(P+name)) for name in ('helper-v1.py', 'learner-v1.py', 'prepare-v1.py', 'proof-v1.py', 'guide-v1.md')}
    source_map = {**original['source_sha256'], str(ORIGINAL): ref(ORIGINAL)['sha256'],
                  str(ASSESSMENT): ref(ASSESSMENT)['sha256'],
                  **{pin['path']: pin['sha256'] for pin in owned.values()}}
    return {'schema': 'e2b_original_K6_current_boot_full_cycle_source_preparation_v1',
            'status': 'HELD_CURRENT_ROOT_SOURCE_REFERENCE_ADMISSION_AND_LIVE_RESOURCES_REQUIRED',
            'original_packet': ref(ORIGINAL), 'assessment': ref(ASSESSMENT), 'owned': owned,
            'authorized_opened_source_pins': opened, 'source_sha256': source_map,
            'source_count': len(source_map),
            'source_only_cost': {'CPU': 45, 'math_threads': 1, 'CUDA_VISIBLE_DEVICES': '',
                'RAM_bytes': 2**30, 'wall_seconds': 120, 'source_bytes_max': 64*2**20,
                'single_file_bytes_max': 32*2**20, 'framework_GPU_model_header_DSO_trace_archive_actions': 0},
            'future_resource_proposal': assessment['proposed_actual_cycle_cost'],
            'future_root_authority_schema': 'e2b_original_K6_current_boot_full_cycle_authority_v1',
            'future_content_schema': 'e2b_original_K6_current_content_root_join_v1',
            'required_root_authority_fields': ['schema', 'passed', 'source_review_passed', 'root_authorized_once',
                'current_boot_id', 'issued_wall_time_ns', 'valid_until_wall_time_ns', 'original_packet',
                'source_preparation', 'source_sha256', 'allowed_external_owners', 'independent_source_review',
                'root_reference_read_cost', 'current_content_join', 'current_owner_review',
                'current_density_reuse_review', 'current_interpreter_review'],
            'required_content_fields': ['schema', 'passed', 'current_boot_id', 'model', 'adapter',
                                        'immutable_full_hash_receipts'],
            'root_packet_changes': ['fresh cycle_id', 'checkpoint_identity.stat[0] only',
                'graphics_session=exact current allowed_external_owners SET', 'exact source map plus PREP selfpin',
                'source_preparation ref', 'current_boot_authority ref'],
            'future_literal_command': ['env', 'E2B_ORIGINAL_K6_CURRENT_ROOT_ADMITTED=1',
                '<ORIGINAL_ACTOR_LEARNER_PYTHON>', str(HERE/(P+'helper-v1.py')),
                '--run', '--packet', '<ABSOLUTE_FRESH_ROOT_PACKET>', '--output', '<ABSOLUTE_CREATE_ONLY_CYCLE_OUTPUT>'],
            'inherited_refs_require_root_read_cost': ['original saved behavior detailed reader and all evidence hashes',
                'head represented operands/FP64 geometry references and source archives',
                'initial/native full adapter identities', 'all250 inherited source/evidence entries'],
            'remaining_gates': ['independent review of this current admission and actual nested parent bindings',
                'root exact current full source map validation including inherited evidence dependencies',
                'root current content/interpreter/header and unchanged density/reference authority',
                'fresh GPU0+GPU2 UUID/owner/lease, ports, Docker, CPU0..13/RAM/disk authority',
                'one original serial K6 real tool/grader cycle; honest zero-step if zero variance',
                'actual source/runtime/reset/Adam/RNG/export/reload/terminal cleanup closure'],
            'dispatch_allowed': False, 'genuine_learner_update_earned': False,
            'whole_model_backward_qualified': False, 'quality_qualified': False,
            'performance_qualified': False, 'complete_cycle_qualified': False}


if __name__ == '__main__':
    raise SystemExit('Default off; build() creates a source preparation only')

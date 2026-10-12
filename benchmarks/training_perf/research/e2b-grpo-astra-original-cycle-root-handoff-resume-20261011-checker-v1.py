"""Read-only original K6 root handoff checker; default off, no authority issuance.

--inspect reads bounded metadata and stats payloads, never opens payloads.
--check validates an already root-issued packet and linked compact authorities.
It does not run the helper, preflight, parent, numerical reader or source hashes.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
P = 'e2b-grpo-astra-original-cycle-root-handoff-resume-20261011-'
HELPER = HERE/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py'
PREP = HERE/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-preparation-v1.json'
ORIGINAL = HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
READINESS = HERE/'e2b-grpo-astra-original-cycle-resume-20261011-readiness-v2.json'
READINESS_SHA = '5ecc49cbca858982db624e60bd6377d3c626e51975c7d99917bd0268f9878832'
CONTENT = HERE/'e2b-grpo-root-currentboot-identity-resume-20261011-result-v1.json'
INTERPRETER = HERE/'e2b-grpo-root-currentboot-interpreter-resume-20261011-result-v1.json'
REFCHECK = HERE/'e2b-grpo-astra-original-cycle-independent-review-resume-20261011-root-runtime-closure-v3.json'


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Metadata:
    def __init__(self):
        self.total = 0
        self.refs = {}

    def read(self, path):
        path = Path(path)
        require(path.is_absolute() and path.suffix == '.json', 'Only absolute JSON metadata')
        before = path.stat()
        require(0 < before.st_size <= 2**21 and self.total+before.st_size <= 16*2**20,
                'Per-file2MiB/total16MiB metadata read cap')
        raw = path.read_bytes()
        after = path.stat()
        require(identity(before) == identity(after) and len(raw) == before.st_size, 'Metadata changed')
        self.total += len(raw)
        self.refs[str(path)] = {'path': str(path), 'bytes': len(raw),
                               'sha256': hashlib.sha256(raw).hexdigest()}
        return json.loads(raw)

    def linked(self, ref):
        require(set(ref) == {'path', 'bytes', 'sha256'}, 'Exact pinned metadata reference')
        result = self.read(ref['path'])
        require(self.refs[ref['path']] == ref, 'Linked metadata changed')
        return result


def identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def current_descriptor(descriptor):
    require(identity(Path(descriptor['path']).stat())[:4] == descriptor['stat'],
            'Current file stat differs from retained full-content receipt')


def inspect(reader):
    original = reader.read(ORIGINAL)
    prep = reader.read(PREP)
    readiness = reader.read(READINESS)
    require(reader.refs[str(READINESS)]['sha256'] == READINESS_SHA
            and readiness['source_fixture_passed'] is True, 'Exact current text-source receipt')
    require(prep['original_packet'] == reader.refs[str(ORIGINAL)], 'Exact retained original packet')
    expected = {**prep['source_sha256'], str(PREP): reader.refs[str(PREP)]['sha256']}
    for path, digest in readiness['current_source_sha256'].items():
        require(prep['source_sha256'].get(path) == digest, 'Current text source is outside/differs from PREP')
    full = reader.read(CONTENT)
    python = reader.read(INTERPRETER)
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    require(full['schema'] == 'e2b_root_currentboot_checkpoint_adapter_full_identity_v1'
            and full['passed'] is True and full['boot_id'] == boot
            and full['fd_and_path_stats_unchanged'] is True, 'Retained actual full-content receipt')
    require(python['schema'] == 'root_currentboot_interpreter_full_identity_v1'
            and python['passed'] is True and python['boot_id'] == boot
            and python['FD_path_stat_unchanged'] is True, 'Retained actual interpreter receipt')
    for descriptor in (full['model'], full['adapter'], python):
        current_descriptor(descriptor)
    require(full['model']['sha256'] == original['full_checkpoint_sha256']
            and full['model']['header_sha256'] == original['checkpoint_identity']['header_sha256']
            and full['model']['stat'][1:] == original['checkpoint_identity']['stat'][1:]
            and full['adapter']['sha256'] == original['identity']['adapter_sha256'],
            'Original represented model/adapter retained hashes differ')
    require(str(Path(python['path']).resolve()) == python['realpath'], 'Interpreter symlink changed')
    closure = reader.read(REFCHECK)
    require(closure['passed'] is True and closure['reference_pytest_exit_code'] == 0
            and closure['baseline_pytest_exit_code'] == 1 and closure['excluded_tests'] == []
            and closure['fresh_resets'] == 2, 'Actual task5 refcheck closure incomplete')
    reader.linked(closure['refcheck'])
    inventory = reader.read(HERE/(P+'reference-inventory-v1.json'))
    model = full['model']; adapter = full['adapter']
    return {'schema': 'e2b_original_K6_readonly_root_handoff_inspection_v1',
        'passed': True, 'current_boot_id': boot, 'expected_source_sha256': expected,
        'retained_text_source_entries': len(readiness['current_source_sha256']),
        'expected_content_model': {'path': model['path'], 'stat': model['stat'],
            'header_sha256': model['header_sha256'], 'full_sha256': model['sha256']},
        'expected_content_adapter': {'path': adapter['path'], 'stat': adapter['stat'],
            'full_sha256': adapter['sha256']}, 'retained_full_hash_receipt': reader.refs[str(CONTENT)],
        'retained_interpreter_receipt': reader.refs[str(INTERPRETER)],
        'retained_text_source_receipt': reader.refs[str(READINESS)],
        'actual_task5_refcheck_closure': reader.refs[str(REFCHECK)],
        'reference_inventory': reader.refs[str(HERE/(P+'reference-inventory-v1.json'))],
        'reference_unique_bytes': inventory['unique_bytes'],
        'reference_nine_process_lower_bound': inventory['nine_process_distinct_read_lower_bound'],
        'full_registry_or_reference_hashes_checked_here': False,
        'dispatch_allowed': False, 'payload_bytes_read': 0,
        'pending': ['root actual full registry/reference validation receipt',
                    'explicit unchanged reference-read cost covering nine admission processes and repeats',
                    'current owner/lease/port/disk/Docker/resource review after SFT isolation ends',
                    'fresh root authority and packet, <=60s at parent entry and <=1260s lifetime']}


def check(reader, path, digest):
    facts = inspect(reader)
    packet = reader.read(path)
    require(reader.refs[str(path)]['sha256'] == digest, 'Root packet hash differs')
    authority = reader.linked(packet['current_boot_authority'])
    prep = reader.linked(packet['source_preparation'])
    content = reader.linked(authority['current_content_join'])
    require(content['model'] == facts['expected_content_model']
            and content['adapter'] == facts['expected_content_adapter']
            and facts['retained_full_hash_receipt'] in content['immutable_full_hash_receipts'],
            'Exact retained model/adapter receipt must join current content authority')
    for ref in content['immutable_full_hash_receipts']:
        reader.linked(ref)
    review = reader.linked(authority['independent_source_review'])
    expected = facts['expected_source_sha256']
    require(review['source_review_passed'] is True and review['blockers'] == []
            and all(review['reviewed_source_sha256'].get(k) == v for k,v in prep['source_sha256'].items()),
            'Complete reviewed PREP source map required')
    # Root records actual reads/reused immutable receipts separately; this
    # checker never calls the runtime's mixed text/binary source hash loop.
    registry = reader.linked(review['registry_validation'])
    require(registry['passed'] is True and registry['current_boot_id'] == facts['current_boot_id']
            and registry['validated_source_sha256'] == expected,
            'Actual current full source union validation receipt required')
    inventory = reader.linked(facts['reference_inventory'])
    require(all(registry['validated_reference_sha256'].get(row['path']) == row['expected_sha256']
                for row in inventory['entries']), 'Retained numerical/behavior/archive closure incomplete')
    cost = reader.linked(authority['root_reference_read_cost'])
    require(cost['passed'] is True and cost['current_boot_id'] == facts['current_boot_id']
            and cost['reference_inventory'] == facts['reference_inventory']
            and cost['max_admission_processes'] == 9
            and cost['total_read_bytes_limit'] >= facts['reference_nine_process_lower_bound']
            and cost['additional_repeat_reads_budgeted'] is True,
            'Explicit full-path unchanged reference-read cost is required')
    density = reader.linked(authority['current_density_reuse_review'])
    original = reader.read(ORIGINAL)
    require(density['passed'] is True and density['current_boot_id'] == facts['current_boot_id']
            and density['density_qualification'] == original['density_qualification']
            and density['numerical_qualification'] == original['numerical_qualification']
            and density['unchanged_runtime_gates'] is True,
            'Original density/numerical semantics and raw runtime gates remain unchanged')
    owners = reader.linked(authority['current_owner_review'])
    require(owners['passed'] is True and owners['current_boot_id'] == facts['current_boot_id']
            and owners['allowed_external_owners'] == authority['allowed_external_owners']
            and owners['reserved_gpus'] == list(range(6)) and owners['GPU6_excluded'] is True,
            'Current root controlled resource/owner review required')
    require(authority['current_interpreter_review'] == facts['retained_interpreter_receipt'],
            'Exact current interpreter full-hash receipt required')
    # This module has stdlib-only imports and the original authority gate is
    # pure metadata comparison. Never invoke prepared(), current_gate(), main().
    require(HELPER.stat().st_size <= 2**20
            and hashlib.sha256(HELPER.read_bytes()).hexdigest() == prep['source_sha256'][str(HELPER)],
            'Exact prepared helper source')
    spec = importlib.util.spec_from_file_location('_original_k6_handoff_gate', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.authority_gate(packet, authority, content, prep, original,
                          boot=facts['current_boot_id'], now_ns=time.time_ns(), initial=True)
    require(packet['source_sha256'] == expected and authority['source_sha256'] == expected,
            'Exact complete source union plus PREP selfpin')
    return {'schema': 'e2b_original_K6_root_packet_readonly_check_v1', 'passed': True,
            'packet': reader.refs[str(path)], 'payload_bytes_read': 0,
            'AP_issued': False, 'queue_or_runtime_actions': 0, 'full_cycle_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--packet', type=Path)
    parser.add_argument('--packet-sha256')
    args = parser.parse_args()
    if not args.inspect and not args.check:
        require(not args.packet and not args.packet_sha256, 'Explicit check required')
        print('DEFAULT_OFF: no authority, payload, framework, GPU or queue actions')
        return
    require(args.inspect != args.check, 'Exactly one read-only mode')
    reader = Metadata()
    if args.inspect:
        require(not args.packet and not args.packet_sha256, 'Inspect never reads an AP/packet')
        result = inspect(reader)
    else:
        require(args.packet and args.packet_sha256, 'Existing root packet/hash required')
        result = check(reader, args.packet, args.packet_sha256)
    result['metadata_bytes_read'] = reader.total
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

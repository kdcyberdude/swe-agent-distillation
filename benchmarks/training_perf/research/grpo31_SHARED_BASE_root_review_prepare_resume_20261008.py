"""Tiny held review proposal for one immutable BASE owner; no authority grant."""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-shared-BASE-first-decision-resume-20261008'
PINS = {
    PREFIX + '-preparation-v1.json': '5a1686e66730e6c85079d6689cbfab7b5bf619ed12b1a7e386345090e4865884',
    PREFIX + '-manifest-preparation-v1.json': '87320dc5ba82bd2c726a8c70ea92cf94f6aa1c1455adddba3c25077ad31e889b',
    PREFIX + '-CPU-source-proof-v1.json': '469060964e7952522d396a49a1bbbeefb5c7b3995879d6914fb8f4461d0ebf4b',
    'grpo31-TRAIN7-shared-BASE-role-source-audit-resume-20261008-v1.json': 'c9f72ab7da985e91afc9be521fe16c97159e493ebe4a3c73c8c4c68559adac97',
}


def link(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def prepare():
    began = time.monotonic()
    if list(os.sched_getaffinity(0)) != [45]:
        raise ValueError('Only the root allocated source-preparation CPU45')
    pins = {name: link(HERE / name) for name in PINS}
    if any(pins[name]['sha256'] != digest for name, digest in PINS.items()):
        raise ValueError('Frozen shared-BASE packet changed')
    prep = json.loads((HERE / (PREFIX + '-preparation-v1.json')).read_text())
    mf = json.loads((HERE / (PREFIX + '-manifest-preparation-v1.json')).read_text())
    proof = json.loads((HERE / (PREFIX + '-CPU-source-proof-v1.json')).read_text())
    proof_source = link(Path(proof['proof_source']['path']))
    if proof_source != proof['proof_source'] or proof['status'] != 'PASS':
        raise ValueError('Exact original source-positive proof required')
    expected_delta = {pins[PREFIX + '-preparation-v1.json']['path']: PINS[PREFIX + '-preparation-v1.json']}
    if mf['source_sha256'] != {**prep['source_sha256'], **expected_delta}:
        raise ValueError('Only the original preparation source may differ in the held manifest')
    small_additions = [pins[PREFIX + '-CPU-source-proof-v1.json'], proof_source,
        pins['grpo31-TRAIN7-shared-BASE-role-source-audit-resume-20261008-v1.json']]
    sizes = [Path(path).stat().st_size for path in mf['source_sha256']]
    result = dict(schema='grpo31_shared_BASE_root_review_field_proposal_v1',
        default_off=True, dispatch_admitted=False, root_authorized_once=False,
        no_authority_granted=True, bindings=pins,
        frozen_worker=link(HERE / 'grpo31_SHARED_BASE_first_decision_resume_20261008.py'),
        original_controller=link(HERE / 'grpo31_actor_gpu5_phase_resume_20261008.py'),
        actual_plan_path=str(HERE / (PREFIX + '-admitted-plan-v1.json')),
        proposed_root_review_path=str(HERE / (PREFIX + '-root-source-admission-v1.json')),
        actual_manifest_path=str(HERE / (PREFIX + '-manifest-v1.json')),
        proposed_plan_flag_changes={'default_off': False, 'dispatch_admitted': True},
        proposed_manifest_flag_changes={'default_off': False, 'dispatch_allowed': True, 'root_authorized_once': True},
        only_new_top_level_plan_field='root_source_admission',
        root_review_link_and_hash_must_enter_plan_source_map=True,
        source_additions_ready=small_additions,
        held_manifest_source_count=len(mf['source_sha256']),
        held_manifest_source_inventory_bytes=sum(sizes), max_source_bytes=max(sizes),
        proposed_actual_plan_source_count=472, proposed_actual_manifest_source_count=473,
        actual_plan_link_and_hash_must_enter_manifest_source_map=True,
        protected_plan_fields=sorted(set(prep) - {'default_off', 'dispatch_admitted', 'source_sha256'}),
        protected_manifest_fields=sorted(set(mf) - {'default_off', 'dispatch_allowed', 'root_authorized_once', 'source_sha256'}),
        full_source_or_payload_rehash_performed=False,
        inherited_lease_validation=dict(kind='diagnostic', GPUs=[5], physical_GPU_UUID='GPU-1738707b-dfa6-96df-839a-a291d4272011',
            CPU_threads=9, RAM_gib=68, timeout_seconds=3600, GPU_memory_mib={'5': 30000},
            environment={}, diagnostic_timing=True, original_global_shared_lock=True,
            GPU_UUID_exclusive_lock=True, no_legacy_active_lab_job=True,
            exact_admitted_plan_SHA_in_queue_sources=True, unchanged_command=mf['command']),
        proposed_root_review_fields=dict(
            explicit_shared_role_authority='grpo31_shared_immutable_BASE_PP1_ROLE_first_decision_v1',
            scope='One original full32760+8 ACTING capacity request and the first genuine unchanged SUMMARY wire body on one fresh actual PP1 BASE physical owner.',
            immutable_zero_adapter_BASE_only=True, actual_physical_owner_in_both_role_links=True,
            original_distinct_owner_validators_unchanged=True, original_collector_binding_eligible=False,
            original_combined_token_ceiling=32768, original_rendered_memory_max_tokens=8192,
            original_SUMMARY_max_tokens=2048, fixed_prompt_tokens=30443,
            fixed_original_seed=2026092900, fixed_original_thinking=False,
            fresh_private_TMP_unit_port_artifact_required=True, exact_template_service_build_preflight_required=True,
            one_launch_one_verified_owner_cleanup=True, no_unverified_process_signal=True,
            retain_queue_lease_during_original_unresolved_owner_drain=True,
            setup_seconds=220, capacity_seconds=50, SUMMARY_seconds=180, cleanup_seconds=45,
            expected_phase_ceiling_seconds=495, original_hard_service_seconds=3300,
            original_hard_stop_seconds=30, controller_seconds=3500, queue_seconds=3600,
            numerical_PP3_to_PP1_SUMMARY_qualified=False, SUMMARY_density_qualified=False,
            optimizer_admission=False, K6_admission=False, full_cycle_admission=False,
            quality_admission=False, hardware_limit_reached=False),
        dispatch_dependency='Root admission only after the six-update large-SFT pair closes; no competing full-six-GPU performance comparison.',
        compatible_following_diagnostic_allocations=dict(shared_BASE={'GPUs': [5], 'CPU': 9, 'RAM_gib': 68},
            TRAIN19={'GPUs': [0], 'CPU': 5, 'RAM_gib': 64}, E2B_kernel={'GPUs': [1], 'CPU': 1, 'RAM_gib': 16},
            total_CPU=15, total_RAM_gib=148, reserve_GPU6_excluded=True),
        proposal_source=link(Path(__file__).resolve()),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
            wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            GPU_HTTP_Docker_framework_calls=0))
    output = HERE / (PREFIX + '-root-review-field-proposal-v1.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare()) if args.prepare else 'DEFAULT_OFF')

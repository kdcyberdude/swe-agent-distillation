"""Explicit saved CPU reviews and current-boot source gates; no runtime actions."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_current_density_probe_v1 as proof

PACKET = LAB / 'reports/single5090_native_K6_launch_chain_v1_CPU_candidate.json'
LEARNER_PACKET = LAB / 'reports/resum_grpo_training_native_value_v5_PP1_CPU_candidate.json'
LEARNER_PACKET_SHA = '8d12fdbf06dce136301fb3c68e2c879bdcffc70d6ee26506195d9aec7b2a5447'
MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
MODEL_RECEIPT_SHA = 'e8c8ae80fa94af816d463bb8bf1839286a4808501324d8315b5f71b504927ab0'
FIRST_CYCLE = LAB / 'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json'
LEARNER_REVIEW = LAB / 'reports/resum_grpo_training_native_value_v5_PP1_independent_peer_review_v1.json'
LEARNER_REVIEW_SHA = 'df95b70d450590eaf010f33426979612983dead7d5e98b79e36de5cc62297a40'


def current_model():
    proof.require(proof.sha(MODEL_RECEIPT) == MODEL_RECEIPT_SHA, 'Exact current-boot3 full model receipt required')
    spec = {'path': str(MODEL_RECEIPT), 'sha256': MODEL_RECEIPT_SHA}
    proof.checkpoint_gate(spec)
    proof.require(proof.load(MODEL_RECEIPT)['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Current kernel boot required')
    return spec


def review_gate(spec, kind, packet_path=PACKET):
    packet = proof.load(packet_path)
    proof.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
        'Sealed CPU source candidate required')
    for relative, digest in packet['source_sha256'].items():
        proof.require(proof.sha(ROOT / relative) == digest, 'Reviewed source changed: ' + relative)
    path = Path(spec['path']).resolve()
    proof.require(path.is_relative_to(LAB / 'reports'), 'Exact independent saved source review required')
    review = proof.checked(spec)
    proof.require(review['kind'] == kind and review['status'] == 'pass'
        and review.get('independent_review') is True and review['source_sha256'] == packet['source_sha256'],
        'Independent passing review must bind every exact candidate source')
    return review


def launch_review(spec):
    return review_gate(spec, 'single5090_native_K6_launch_chain_v1_independent_source_review')


def learner_review(spec):
    proof.require(proof.sha(LEARNER_PACKET) == LEARNER_PACKET_SHA, 'Frozen V5 CPU migration packet changed')
    proof.require(spec == {'path': str(LEARNER_REVIEW), 'sha256': LEARNER_REVIEW_SHA}, 'Exact actual peer review namespace required')
    row = proof.checked(spec)
    proof.require(row['kind'] == 'resum_grpo_training_native_value_v5_PP1_independent_peer_review_v1'
        and row['status'] == 'pass_CPU_source_scope_only' and row['reviewer'] == '/root/reboot_base_actor_namespace'
        and row['blocking_source_findings'] == [] and row['actual_runtime_admission'] is False
        and row['reviewed_packet'] == {'path': str(LEARNER_PACKET), 'sha256': LEARNER_PACKET_SHA}
        and row['verified_source_closure_counts'][str(LEARNER_PACKET.relative_to(ROOT))] == 228,
        'Actual independent CPU review and its source scope required')
    packet = proof.load(LEARNER_PACKET)
    for relative, digest in {**packet['source_sha256'], **row['source_and_evidence_sha256']}.items():
        proof.require(proof.sha(ROOT / relative) == digest, 'Independent source/evidence changed: ' + relative)
    return row


def pinned(spec):
    path = Path(spec['path']).resolve()
    proof.require(path.is_relative_to(ROOT) and proof.sha(path) == spec['sha256'], 'Exact pinned input required')
    return {str(path.relative_to(ROOT)): spec['sha256']}


def source_pins():
    proof.require(proof.sha(LEARNER_PACKET) == LEARNER_PACKET_SHA, 'Frozen V5 CPU migration packet changed')
    packet = proof.load(LEARNER_PACKET)
    pins = dict(packet['source_sha256'])
    for path in (Path(__file__), LEARNER_PACKET, MODEL_RECEIPT):
        pins[str(path.relative_to(ROOT))] = proof.sha(path)
    for relative, digest in pins.items():
        proof.require(proof.sha(ROOT / relative) == digest, 'Launch source changed: ' + relative)
    return pins


def first_cycle_gate(spec):
    proof.require(Path(spec['path']).resolve() == FIRST_CYCLE, 'Exact ROOT completed first-cycle receipt required')
    row = proof.checked(spec)
    proof.require(row['kind'] == 'actual_strict_native_K6_update_export_sync_resume_cycle_v1'
        and row['status'] == 'pass' and row['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and row['actual_nonzero_update_verified'] is True and row['all6_restore_verified'] is True
        and row['actual_updated_native_adapter_sync_verified'] is True,
        'Actual nonzero update/export/sync/all6 resume must finish before later generation')
    export = row['export_checkpoint']
    directory = Path(export['path']).resolve(strict=True)
    proof.require(directory == LAB / 'experiments/RESUMNATIVEK6UPDATE1/updated'
        and export['policy_version'] == 'native-p1' and export['updates_completed'] == 1,
        'Exact first actual immutable V4 checkpoint required')
    state = proof.load(directory / 'training_state.json')
    proof.require(state['contract']['kind'] == 'resum_grpo_training_native_value_v4'
        and state['policy_version'] == export['policy_version'] and state['updates_completed'] == 1
        and state['adapter_sha256'] == export['adapter_tensor_sha256'], 'First-cycle export identity changed')
    pins = row['source_and_raw_proofs']
    proof.require(bool(pins) and pins.get(str((directory / 'training_state.json').relative_to(ROOT)))
        == proof.sha(directory / 'training_state.json'), 'First-cycle original state proof missing')
    for relative, digest in pins.items():
        path = (ROOT / relative).resolve()
        proof.require(path.is_relative_to(ROOT) and proof.sha(path) == digest, 'First-cycle raw proof changed: ' + relative)
    return row

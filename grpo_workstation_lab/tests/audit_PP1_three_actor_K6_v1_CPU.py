"""Seal an additive CPU source candidate; does not admit any GPU or service."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]; ROOT = LAB.parent
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import PP1_three_actor_K6_gate_v1 as gate
import resum_grpo_training_native_value_v6 as learner
import resum_grpo_training_native_value_v5 as previous
import prepare_native_current_head_values_v5 as producer
import fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v1 as entry
import fresh_grounded_K6_capture_PP1_three_actor_v1 as capture
import single5090_native_policy_actor_parent_v3 as actor
import launch_resum_native_K6_update_parent_v4 as update
import launch_PP1_three_actor_parallel_support_v1 as parallel


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def create(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')


def main():
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    names = ('paper_segment_loss', 'native_surrogate_value', 'backward_segment', 'guarded_optimizer_step',
        'save_adapter', 'restore_resume', '_update', 'audit_rollout_parity', 'independent_head_values', 'update')
    identities = {name: getattr(learner, name).__code__ == getattr(previous, name).__code__ for name in names}
    assert all(identities.values())
    modules = {entry: ('main', 'run_attempt', '_original_run_attempt', 'validate_episode', 'agent_case'),
        capture: ('main', 'install_capture'), actor: ('main', 'worker', '_actor_worker', 'build', 'source_pins', 'environment'),
        update: ('main', 'cpu_ready', '_cpu_ready_v4', 'build', '_build_v4', 'execute', '_execute_v4', 'release_worker'),
        learner: ('_native_head_parser_impl', 'verify_native_values', 'verify_resume', 'restore_resume', '_same_contract_resume'),
        producer: ('prepare',), parallel: ('resource_preflight', 'launch')}
    namespaces = {module.__name__: {name: getattr(module, name).__globals__ is module.__dict__ for name in names}
        for module, names in modules.items()}
    assert all(all(checks.values()) for checks in namespaces.values())
    log = LAB / 'reports/test_PP1_three_actor_K6_v1_CPU_v6.log'
    assert 'Ran 11 tests' in log.read_text() and log.read_text().rstrip().endswith('OK')
    old_packet = LAB / 'reports/single5090_native_K6_launch_chain_v1_CPU_candidate.json'
    assert sha(old_packet) == '1b1995c69dcbcc5bc0c8e580d34ca670e9a7d24b9bac7c667ef354b46f89a4b5'
    old = json.loads(old_packet.read_text())
    assert len(old['source_sha256']) == 335
    assert all(sha(ROOT / path) == digest for path, digest in old['source_sha256'].items())
    audit_path = LAB / 'reports/PP1_three_actor_K6_v1_readiness_audit_v1.json'
    audit = {'schema_version': 1, 'kind': 'PP1_three_actor_K6_v1_readiness_audit_v1', 'status': 'pass_CPU_source_scope_only',
        'UTC': datetime.now(timezone.utc).isoformat(), 'author': '/root/reboot_pp1_actor_launch_prep',
        'unchanged_V5_core_code_identity': identities, 'effective_function_globals': namespaces,
        'unchanged_335_source_pins_verified': True, 'tests': 11, 'CPU_log': {'path': str(log), 'sha256': sha(log)},
        'CUDA_initialized': torch.cuda.is_initialized(), 'GPU_actions': 0, 'HTTP_requests': 0,
        'services_launched': 0, 'leases_written': 0, 'runtime_admission': False, 'independent_review': False,
        'scope': 'Mocked actor/native witnesses plus real tiny CPU AdamW and six optimizer/RNG restores; no policy, capacity or speed qualification',
        'preserved_CPU_failures': [
            {'log': 'test_PP1_three_actor_K6_v1_CPU_v2.log', 'cause': 'Missing source/provenance fixture files in added effective CPU parent check'},
            {'log': 'test_PP1_three_actor_K6_v1_CPU_v3.log', 'cause': 'Missing previous-export training_state fixture required by unchanged runtime_contract'},
            {'log': 'test_PP1_three_actor_K6_v1_CPU_v4.log', 'cause': 'Negative fixture expected ValueError; unchanged parent require raises RuntimeError'}],
        'smallest_fixes': 'Create missing CPU fixture bytes and match the original parent exception type; original training math unchanged',
        'new_actor_worker_packet_count': 11, 'aggregate_pool_RAM_limit_GiB': 220, 'global_usable_RAM_limit_unchanged_GiB': 224,
        'CPU_threads_limit': 48, 'fixed_pool_CPU_threads': 40,
        'new_runtime_gates': ['Actual first V4 strict update/export/sync/full6 resume receipt on current boot',
            'Actual numeric32760+8 PP1 capacity per GPU UUID0/1/5 with peak-free device reserve2GiB',
            'Actual PP1 capacity cgroup MemoryPeak<=40GiB and original64GiB cap/noSwap before each48GiB actor',
            'Reviewed frozen48 successor from its actual original PP3 MemoryPeak; no PP1 interpretation',
            'Actual ordinary updated HTTP strict native head/all60/selected nonzero adapter bytes for each immutable owner',
            'Independent source review of this exact new candidate; reuse df95 unchanged V5 core review',
            'Every original per-attempt call/action/interval plus mean<=0.02/max<=0.1 native gate before update',
            'Explicit original V4/V5 full6 source/contract/checkpoint compatibility; strict sameV6 resume thereafter']}
    create(audit_path, audit)
    paths = [
        LAB / 'adapters' / name for name in ('PP1_three_actor_binding_v1.py', 'resum_grpo_training_native_value_v6.py',
            'prepare_native_current_head_values_v5.py', 'native_value_PP1_multi_resume_compatibility_v1.py',
            'fresh_grounded_K6_capture_PP1_three_actor_v1.py', 'fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v1.py')]
    paths += [LAB / 'orchestration' / name for name in ('PP1_three_actor_K6_gate_v1.py', 'lease_run_PP1_three_actor_v1.py',
        'launch_PP1_three_actor_parallel_support_v1.py', 'single5090_native_policy_export_reader_v3.py',
        'single5090_native_policy_actor_parent_v3.py', 'launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v1.py',
        'launch_resum_native_K6_update_parent_v4.py')]
    paths += [Path(__file__), LAB / 'tests/test_PP1_three_actor_K6_v1.py', old_packet, audit_path,
        LAB / 'reports/single5090_native_K6_launch_chain_v1_independent_source_review.json',
        LAB / 'reports/single5090_native_K6_launch_chain_v1_ROOT_focused_checks_v1.log']
    paths += [LAB / 'reports' / ('test_PP1_three_actor_K6_v1_CPU_v%d.log' % version) for version in range(1, 7)]
    pins = {**old['source_sha256'], **{str(path.relative_to(ROOT)): sha(path) for path in paths}}
    pins = dict(sorted(pins.items())); assert all(sha(ROOT / path) == digest for path, digest in pins.items())
    plan = json.loads((LAB / 'orchestration/prespecified_fastapi14301_updated_K6_task5_24_plan_v1.json').read_text())
    packet = {'schema_version': 1, 'kind': 'PP1_three_actor_K6_v1_CPU_candidate', 'CPU_checks_status': 'pass',
        'CPU_checks_passed': 11, 'CUDA_initialized': False, 'source_sha256': pins,
        'author_audit': {'path': str(audit_path), 'sha256': sha(audit_path)}, 'actual_runtime_admission': False,
        'GPU_policy_capacity_or_speed_qualification': False, 'new_group_proof_schema': 2,
        'new_group_proof_kind': 'resum_multi_actor_native_current_action_values_v1',
        'single_owner_proofs_relabelled': False, 'unchanged_V5_core_code_identity': identities,
        'fixed_attempt_actor_indices': [0, 1, 2, 0, 1, 2], 'disjoint_actor_queues': [[0, 3], [1, 4], [2, 5]],
        'original_prespecified_seed_plan': plan, 'parallel_attempts': 3,
        'pool_host_RAM_layout_GiB': {'three_PP1': [48, 48, 48], 'frozen_PP3': 48, 'controller': 4, 'three_Docker': [8, 8, 8]},
        'pool_host_RAM_limit_GiB': 220, 'pool_CPU_threads': 40, 'CPU_limit': 48,
        'runtime_gates': audit['new_runtime_gates'], 'sealed_one_binding_chain_unchanged': {'path': str(old_packet), 'sha256': sha(old_packet)},
        'new_execution_inputs': {'collector': str(LAB / 'orchestration/launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v1.py'),
            'producer': str(Path(producer.__file__)), 'update_parent': str(Path(update.__file__)),
            'full6_resume_compatibility': str(LAB / 'adapters/native_value_PP1_multi_resume_compatibility_v1.py'),
            'actor_parent': str(Path(actor.__file__))}}
    create(gate.PACKET, packet)
    assert not torch.cuda.is_initialized()
    print(json.dumps({'status': 'sealed_CPU_source_candidate', 'path': str(gate.PACKET), 'sha256': sha(gate.PACKET),
        'source_pins': len(pins), 'tests': 11, 'CUDA_initialized': False, 'runtime_admission': False}))


if __name__ == '__main__': main()

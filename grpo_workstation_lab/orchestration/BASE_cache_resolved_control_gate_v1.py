"""Exact ROOT control verdict for a full zero-step diagnostic; no promotion gate."""
import math
from pathlib import Path

import single5090_native_K6_launch_chain_gate_v1 as common

proof = common.proof
ROOT, LAB = common.ROOT, common.LAB
PACKET = LAB / 'reports/launch_qat_native_marlin_BASE_repeat_control_parent_v1_CPU_candidate.json'
PACKET_SHA = 'a1054553a8ddbc5da20fcec8be1c723d37bbc9b291aa12835300060b4492bbf0'
REVIEW = LAB / 'reports/qat_native_marlin_BASE_repeat_control_parent_v1_independent_source_review.json'
REVIEW_SHA = 'bf3d6d074d80e0b60a1ac9541745cfef1bc2f4750502f0ac22aab61db554201e'
BRANCHES = ('baseline0', 'baseline1', 'whole_cpu_cache')
PAIRS = ('baseline0_vs_baseline1', 'baseline1_vs_cache', 'baseline0_vs_cache')


def raw_outcome(result):
    """ROOT can copy these actual values; this helper grants no admission."""
    first = result['branches']['baseline0']
    return {'all240_prepared_buffers_exact': all(result['branches'][name]['cache_profile']['prepared_buffers']
            == first['cache_profile']['prepared_buffers'] for name in BRANCHES),
        'selected_forward_outputs_exact_to_baseline0': {name:
            result['branches'][name]['actual_learner_selected_forward_outputs']
            == first['actual_learner_selected_forward_outputs'] for name in BRANCHES},
        'gradient_comparisons': {name: {key: result['gradient_comparisons'][name][key]
            for key in ('all_six_ranks_exact_equal', 'global_elements', 'global_unequal_elements',
                'global_max_abs_difference', 'global_relative_l2_difference', 'global_cosine_similarity')}
            for name in PAIRS}}


def verify(spec):
    verdict = proof.checked(spec)
    proof.require(Path(spec['path']).resolve().parent == LAB / 'reports'
        and verdict.get('kind') == 'ROOT_BASE_cache_resolved_control_verdict_v1'
        and verdict.get('status') == 'pass'
        and verdict.get('current_boot_id') == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and verdict.get('root_control_resolved_for_full_zero_step_diagnostic') is True
        and isinstance(verdict.get('resolution'), str) and bool(verdict['resolution'].strip())
        and verdict.get('production_admission') is False and verdict.get('comparison_tolerance') is None,
        'Actual current-boot explicit ROOT resolved control verdict required; no new gradient tolerance')
    proof.require(verdict['control_candidate_packet'] == {'path': str(PACKET), 'sha256': PACKET_SHA}
        and verdict['independent_control_source_review'] == {'path': str(REVIEW), 'sha256': REVIEW_SHA},
        'Exact independently reviewed control source required')
    packet, review = proof.checked(verdict['control_candidate_packet']), proof.checked(verdict['independent_control_source_review'])
    proof.require(review['status'] == 'pass_CPU_source_scope_only' and review['CPU_checks']['CUDA_initialized'] is False
        and review['reviewed_packet'] == verdict['control_candidate_packet']
        and review['independent_review'] is True and review['blocking_source_findings'] == [],
        'Independent sealed control source review must pass')
    for relative, digest in packet['source_sha256'].items():
        proof.require(proof.sha(ROOT / relative) == digest, 'Control source changed: ' + relative)
    manifest, owner = proof.checked(verdict['manifest']), proof.checked(verdict['parent_owned'])
    common.first_cycle_gate(manifest['first_cycle_receipt'])
    artifact = Path(manifest['resource_request']['artifact_root']).resolve()
    proof.require(artifact.parent == LAB / 'experiments'
        and Path(verdict['manifest']['path']).resolve() == artifact / 'manifest.json'
        and Path(verdict['parent_owned']['path']).resolve() == artifact / 'parent_owned_v1.json'
        and manifest['kind'] == 'qat_native_marlin_BASE_repeat_control_parent_v1'
        and manifest['unit'] == owner['unit'] and manifest['id'] == artifact.name
        and owner['control_group'].endswith('/' + manifest['unit'])
        and manifest['comparison_branches'] == list(BRANCHES)
        and manifest['partial_workload'] is True and manifest['selected_original_calls'] == 6
        and manifest['optimizer_steps'] == 0 and manifest['exports'] == 0
        and manifest['input_consumption'] is False and manifest['candidate_checkpoint_consumption'] is False
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact actual ROOT-owned original partial repeat control required')
    requested = manifest['control_deterministic_algorithms']
    backend = {'control_deterministic_algorithms': requested, 'control_deterministic_warn_only': False,
        'attention_backend': 'unchanged_forced_EFFICIENT_ATTENTION'}
    proof.require(type(requested) is bool and manifest['control_deterministic_warn_only'] is False
        and verdict['branch_backend'] == backend
        and (not requested or 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in manifest['command']),
        'Exact COMMON branch backend must be declared and preserved')
    results = verdict['rank_results']
    proof.require(set(results) == {str(rank) for rank in range(6)}, 'All6 actual control rank receipts required')
    links = [spec, verdict['control_candidate_packet'], verdict['independent_control_source_review'],
        verdict['manifest'], verdict['parent_owned']]
    outcomes, initial_adapter = {}, None
    for rank in range(6):
        link = results[str(rank)]
        proof.require(Path(link['path']).resolve() == artifact / f'rank_{rank}_result.json',
            'Exact original control rank artifact required')
        result = proof.checked(link)
        proof.require(result['rank'] == rank and result['manifest_sha256'] == verdict['manifest']['sha256']
            and result['source_sha256'] == manifest['source_sha256']
            and result['invocation_id'] == owner['invocation_id']
            and result['worker_cgroup'] == '0::' + owner['control_group']
            and result['comparison_control'] is True and result['control_deterministic_algorithms'] is requested
            and result['branch_order'] == list(BRANCHES) and result['initial_BASE_diagnostic'] is True
            and result['partial_workload'] is True and result['selected_original_calls'] == 6
            and result['optimizer_steps'] == 0 and result['exports'] == 0 and result['checkpoint_loads'] == 0
            and result['input_consumption'] is False and result['candidate_checkpoint_consumption'] is False
            and result['CPU_CUDA_RNG_exact'] is True and result['AdamW_state_unchanged'] is True
            and result['historical_input_files_unchanged'] is True
            and result['complete_group_backward'] is False and result['complete_cycle_verified'] is False
            and result['full_K6_speed_qualification'] is False,
            'Actual same-state zero-step all6 partial control scope required')
        buffers, outputs = None, None
        forward = {}
        for name in BRANCHES:
            branch = result['branches'][name]
            profile = branch['cache_profile']
            proof.require(branch['branch'] == name and branch['control_deterministic_algorithms'] is requested
                and branch['control_deterministic_warn_only'] is False
                and branch['training_macro_rounds'] == branch['training_backwards'] == 1
                and branch['original_group_calls'] == 144 and branch['selected_original_calls'] == 6
                and branch['original_native_objective_loss_exact'] is True
                and math.isfinite(branch['grad_norm']) and branch['grad_norm'] > 0
                and branch['original_native_audit']['strict_native_current_behavior_parity_passed'] is True
                and branch['original_native_audit']['calls'] == 144 and branch['original_native_audit']['actions'] == 61527
                and len(profile['prepared_buffers']) == 240 and profile['prepared_unique_bytes'] == 16535715840,
                'Complete original native audit/finite named gradient/all240 prepared evidence required')
            if buffers is None:
                buffers, outputs = profile['prepared_buffers'], branch['actual_learner_selected_forward_outputs']
            if initial_adapter is None: initial_adapter = branch['initial_adapter_sha256']
            proof.require(branch['initial_adapter_sha256'] == initial_adapter,
                'Every rank/branch must retain the identical initial BASE adapter')
            proof.require(profile['prepared_buffers'] == buffers, 'All240 bytes must match baseline0 for all branches')
            forward[name] = branch['actual_learner_selected_forward_outputs'] == outputs
            proof.require(forward[name], 'Selected original-call forward outputs must match baseline0')
            gradient = branch['diagnostic_gradients']; path = Path(gradient['path']).resolve()
            proof.require(path == artifact / name / f'gradients-rank{rank}.safetensors'
                and proof.sha(path) == gradient['sha256'] and bool(gradient['named_local_gradients']),
                'Actual named unclipped local gradient payload required')
            links.append({'path': str(path), 'sha256': gradient['sha256']})
        comparisons = result['gradient_comparisons']
        proof.require(set(comparisons) == set(PAIRS), 'All three exact raw gradient comparisons required')
        for name in PAIRS:
            value = comparisons[name]
            proof.require(value['comparison_tolerance'] is None and value['production_admission'] is False
                and value['all_six_ranks_exact_equal'] is True and value['global_unequal_elements'] == 0
                and value['global_max_abs_difference'] == value['global_relative_l2_difference'] == 0
                and all(math.isfinite(value[key]) for key in ('global_max_abs_difference',
                    'global_relative_l2_difference', 'global_cosine_similarity')),
                'Raw gradients must remain reported without a guessed tolerance')
        outcomes[str(rank)] = raw_outcome(result)
        links.append(link)
    proof.require(verdict['raw_outcome'] == outcomes,
        'ROOT verdict must preserve exact actual all6 raw outcomes, including negative comparisons')
    pins = {}
    for link in links: pins.update(common.pinned(link))
    return {'verdict': verdict, 'branch_backend': backend, 'source_and_evidence_sha256': pins,
        'raw_outcome': outcomes, 'production_admission': False, 'full_K6_speed_qualification': False}

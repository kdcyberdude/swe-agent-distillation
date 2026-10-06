"""CPU-only gate for ROOT's actual useful six-call cache signal; no speed claim."""
import math
from pathlib import Path

import single5090_native_K6_launch_chain_gate_v1 as common

proof = common.proof
ROOT, LAB = common.ROOT, common.LAB
PARTIAL = LAB / 'experiments/RESUMBASECACHEPARTIAL1'
RECEIPT = LAB / 'reports/actual_BASE_partial_cache_comparison_v1.json'
PACKET = LAB / 'reports/launch_qat_native_marlin_BASE_partial_parent_v1_CPU_candidate.json'
PACKET_SHA = 'ea300c58c599057e3dba09cfa88b7c1969b439dccc61c9acfab733555b1cf269'


def verify(spec):
    proof.require(Path(spec['path']).resolve() == RECEIPT, 'Exact ROOT useful partial-cache receipt required')
    row = proof.checked(spec)
    proof.require(row.get('kind') == 'actual_BASE_partial_cache_comparison_v1' and row.get('status') == 'pass'
        and row.get('root_useful_cache_signal') is True and row.get('current_boot_id')
        == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and row.get('candidate_packet') == {'path': str(PACKET), 'sha256': PACKET_SHA}
        and row.get('artifact_root') == str(PARTIAL), 'Actual current-boot ROOT component signal required')
    packet = proof.checked(row['candidate_packet'])
    for relative, digest in packet['source_sha256'].items():
        proof.require(proof.sha(ROOT / relative) == digest, 'Component source changed: ' + relative)
    manifest = proof.checked(row['manifest'])
    owner = proof.checked(row['parent_owned'])
    proof.require(Path(row['manifest']['path']).resolve() == PARTIAL / 'manifest.json'
        and Path(row['parent_owned']['path']).resolve() == PARTIAL / 'parent_owned_v1.json'
        and manifest['kind'] == 'qat_native_marlin_BASE_partial_parent_v1'
        and manifest['id'] == PARTIAL.name and manifest['unit'] == owner['unit']
        and manifest['partial_workload'] is True and manifest['selected_original_calls'] == 6
        and manifest['optimizer_steps'] == 0 and manifest['exports'] == 0
        and manifest['input_consumption'] is False and manifest['candidate_checkpoint_consumption'] is False
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Original partial manifest/owner/source/no-step scope changed')
    pins = {str(PACKET.relative_to(ROOT)): PACKET_SHA}
    links = [row['manifest'], row['parent_owned']]
    results = row['rank_results']
    proof.require(set(results) == {str(rank) for rank in range(6)}, 'All6 actual component rank receipts required')
    times = None
    for rank in range(6):
        link = results[str(rank)]
        proof.require(Path(link['path']).resolve() == PARTIAL / f'rank_{rank}_result.json', 'Exact component rank namespace required')
        result = proof.checked(link)
        proof.require(result['rank'] == rank and result['manifest_sha256'] == row['manifest']['sha256']
            and result['source_sha256'] == manifest['source_sha256']
            and result['invocation_id'] == owner['invocation_id']
            and result['worker_cgroup'] == '0::' + owner['control_group']
            and result['partial_workload'] is True and result['selected_original_calls'] == 6
            and result['complete_group_backward'] is False and result['complete_cycle_verified'] is False
            and result['full_K6_speed_qualification'] is False and result['initial_BASE_diagnostic'] is True
            and result['optimizer_steps'] == 0 and result['exports'] == 0 and result['checkpoint_loads'] == 0
            and result['input_consumption'] is False and result['candidate_checkpoint_consumption'] is False
            and result['CPU_CUDA_RNG_exact'] is True and result['AdamW_state_unchanged'] is True
            and result['historical_input_files_unchanged'] is True,
            'Every rank must be actual same-state initial BASE partial zero-step evidence')
        baseline, candidate = (result['branches'][name] for name in ('baseline', 'whole_cpu_cache'))
        for branch in (baseline, candidate):
            proof.require(branch['original_group_calls'] == 144 and branch['selected_original_calls'] == 6
                and branch['training_macro_rounds'] == branch['training_backwards'] == 1
                and branch['original_native_objective_loss_exact'] is True
                and math.isfinite(branch['grad_norm']) and branch['grad_norm'] > 0
                and branch['original_native_audit']['strict_native_current_behavior_parity_passed'] is True
                and branch['original_native_audit']['calls'] == 144 and branch['original_native_audit']['actions'] == 61527,
                'Actual original native audit/objective/finite gradient evidence required')
        profile = candidate['cache_profile']
        proof.require(profile['whole_CPU_cache_enabled'] is True and len(profile['prepared_buffers']) == 240
            and profile['prepared_unique_bytes'] == 16535715840
            and profile['prepared_buffers'] == baseline['cache_profile']['prepared_buffers']
            and candidate['all240_packed_buffers_match_baseline'] is True
            and profile['prepare_calls_that_repacked'] <= baseline['cache_profile']['prepare_calls_that_repacked'],
            'Actual all240 identical prepared buffers and measured cache use required')
        for branch in (baseline, candidate):
            gradients = branch['diagnostic_gradients']
            path = Path(gradients['path']).resolve()
            proof.require(path == PARTIAL / branch['branch'] / f'gradients-rank{rank}.safetensors'
                and proof.sha(path) == gradients['sha256'] and bool(gradients['named_local_gradients']),
                'Actual saved named local diagnostic gradient payload required')
            pins[str(path.relative_to(ROOT))] = gradients['sha256']
        comparison = result['gradient_comparison']
        proof.require(comparison['comparison_tolerance'] is None and comparison['production_admission'] is False
            and all(math.isfinite(comparison[name]) for name in ('global_max_abs_difference',
                'global_relative_l2_difference', 'global_cosine_similarity')), 'Actual gradient deviations must be reported without new tolerance')
        actual_times = result['backward_elapsed_max_rank_seconds']
        proof.require(set(actual_times) == {'baseline', 'whole_cpu_cache'}
            and all(math.isfinite(value) and value > 0 for value in actual_times.values()), 'Actual positive paired elapsed times required')
        if times is None: times = actual_times
        proof.require(actual_times == times, 'All6 paired max-rank times differ')
        links.append(link)
    for link in links:
        pins.update(common.pinned(link))
    pins.update(common.pinned(spec))
    return {'receipt': row, 'source_and_evidence_sha256': pins, 'actual_partial_backward_max_rank_seconds': times,
        'complete_group_backward': False, 'full_K6_speed_qualification': False, 'new_gradient_tolerance': None}

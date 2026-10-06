"""Seal the bounded feasible assessment only after final comparison and owned cleanup."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
OUT = Path(__file__).with_suffix('')
DEADLINE = '2026-10-03T02:04:35.983840Z'
# Each bounded summary is verified; its transitive raw/source closure was already rejoined.
PINS = {
    'actual_factory25_fullmodel32768_backward_verified_v1': '41f3870d3971a0de14d2fc6f98b179cd80620e96886378f7015e29d520c253a5',
    'actual_genuine_K6_engineering27_cycle_verified_v1': 'adb0dd6764c54f47bf37c47a99cdae6870ba8879ef6cc97750864c50edc2e02f',
    'actual_engineering27_parallel_neutral_serving_verified_v1': '2aa2815c8952adfe18355f1a7da97956f18e50d0101b3f4e8d2cd22becca27a5',
    'reproduction_evidence_inventory_CPU_v1': '6eabe7d1a36a7342e198cd76d81ae4242d02d44b1041c7f56656cbbd4326ac68',
    'current_32k_K6_policy_fidelity_recommendation_gate_independent_CPU_audit_v1': '6b01f45e8cf55c9be5f448c2d6e24e9bec26f5680cf043a4bd458bffc8d639d4',
    'quality_warm_actor_pilot1_independent_CPU_outcomes_v1': '84988c0fb7eaa7b706dbaef3eb2ee6202c94f90a50ce005d83a1ec67aa46fdcc',
    'summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1': 'f1d8b56df425d66a3b93e11648697606d5a7514650a3f685241364480645eb53',
    'recovered_TRAIN_K6_actual_count_replay_cost_decision_CPU_v1': 'f45308325e69e19944db90d973ab78c06f995ab932e590aa47713b1f5d1db610',
    'root_final_scientific_stop_decision_v1': 'd85c7f2df17181e5420f3ec8ea97a9bec16b6020a031377802c2130a4e570a47',
    'long32k_train_K6_all6_CPU_binding_parent_actual_terminal_v1': '576fbafdb282b796d66836e2785e9710f5c9a70de505b7e0b7de6f8c579b9bab',
}
CAPACITY = 'experiments/WARM5090BALANCED32KCAPACITY3/parent_actual_capacity_terminal_cleanup_v1.json'
CAPACITY_SHA = '50c47f760a627cdbc62380ed056620680a1422e92a7763eca46d04a937953b18'
RECOVERED_SHA = 'fe99ab0095c481b4f80f465dde1b2106d68f41a0808a97053076c4f84bfd53df'
PARALLEL_SHA = '1a20b35ed618f106a1ad658a4255a6f03e5fdad1b2d8d198076d383ff7c8c6f4'
ARMS = ('append262k', 'recent32k', 'summary32k')


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_pinned(path, expected, pins):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    check(actual == expected, f'Changed evidence: {path}')
    pins[str(path.relative_to(ROOT))] = {'sha256': actual, 'bytes': len(raw)}
    return json.loads(raw)


def build(controlled_sha, cleanup_sha, utilization_sha):
    pins = {}
    docs = {name: load_pinned(LAB / 'reports' / (name + '.json'), sha, pins)
            for name, sha in PINS.items()}
    capacity = load_pinned(LAB / CAPACITY, CAPACITY_SHA, pins)
    parallel = load_pinned(ROOT / 'workstation_campaign/current_parallel_dispatch_v39.json', PARALLEL_SHA, pins)
    check({job['id'] for job in parallel['jobs']} == {'LONG32KSUMMARYACTOR2', 'LONG32KTRAINK6COLLECT1',
          'CONTROLLEDRESUM4090ACTOR1', 'CONTROLLEDRESUM4090PANEL3'}, 'Parallel collection/comparison ownership changed')
    controlled = load_pinned(LAB / 'reports/controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json',
                             controlled_sha, pins)
    cleanup = load_pinned(LAB / 'reports/root_all_owned_campaign_terminal_cleanup_v1.json', cleanup_sha, pins)
    utilization = load_pinned(LAB / 'reports/final_parallel_GPU_snapshot_CPU_readout_v1.json', utilization_sha, pins)
    check(utilization['status'] == 'final_saved_snapshot_readout'
          and utilization['whole_campaign_duty_cycle_measured'] is False,
          'Final saved GPU snapshot interpretation is absent or overclaims duty cycle')
    check(controlled['status'] == 'sealed_all18_fixed_cells' and controlled['terminal_cells'] == 18
          and controlled['pending_cells'] == 0 and len(controlled['records']) == 18,
          'All 18 original controlled cells must be terminal before sealing')
    check([t['task_number'] for t in controlled['paired_triplets']] == [3, 4, 8, 19, 30, 2],
          'Fixed canonical task denominator changed')
    check(all(t['all3_terminal'] and t['matching_source_reset_harness_grader_receipts']
              for t in controlled['paired_triplets']), 'Incomplete three-arm reset evidence')
    check(cleanup['status'] == 'pass' and cleanup['all_owned_campaign_jobs_closed'] is True
          and cleanup['active_owned_jobs'] == [], 'Exact owned campaign cleanup is incomplete')
    backward = docs['actual_factory25_fullmodel32768_backward_verified_v1']
    cycle = docs['actual_genuine_K6_engineering27_cycle_verified_v1']
    neutral = docs['actual_engineering27_parallel_neutral_serving_verified_v1']
    inventory = docs['reproduction_evidence_inventory_CPU_v1']
    audit = docs['current_32k_K6_policy_fidelity_recommendation_gate_independent_CPU_audit_v1']
    pilot = docs['quality_warm_actor_pilot1_independent_CPU_outcomes_v1']
    fidelity = docs['summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1']
    cost = docs['recovered_TRAIN_K6_actual_count_replay_cost_decision_CPU_v1']
    binding = docs['long32k_train_K6_all6_CPU_binding_parent_actual_terminal_v1']
    stop = docs['root_final_scientific_stop_decision_v1']
    check(backward['combined_tokens'] == 32768 and backward['all_six_actual_forward_backward_pass'],
          'Required actual 32768 backward proof absent')
    check(cycle['optimizer_steps'] == 1 and cycle['actual_all6_zero_step_restore_verified']
          and cycle['restore_extra_optimizer_steps'] == 0, 'Required genuine update/restore proof absent')
    check(neutral['actual_updated_adapter_neutral_serving_verified'] and neutral['request_count'] == 8,
          'Actual parallel adapter transport proof absent')
    check(capacity['combined_tokens'] == 32768 and capacity['input_tokens'] == 16384
          and capacity['output_tokens'] == 16384 and capacity['actual_native_all3PP_join_verified'],
          'Required balanced current actor capacity proof absent')
    check(binding['status'] == 'pass' and binding['original_source_action_rejoin_complete']
          and binding['original_errors_preserved'] and binding['source_pins_rejoined'] == 284994,
          'All6 native/source/action binding proof absent')
    check(binding['actual_output']['sha256'] == cost['actual_all_six_evidence']['sha256'] == RECOVERED_SHA
          and binding['actual_output']['bytes'] == cost['actual_all_six_evidence']['bytes'] == 143600493,
          'Recovered proof anchors differ')
    recovered_path = Path(binding['actual_output']['path'])
    check(recovered_path.stat().st_size == 143600493, 'Recovered evidence size changed')
    group = cost['actual_training_group']
    check(group['planned_and_terminal_denominator'] == 6 and group['rewards'] == [0, 0, 0, 1, 0, 0]
          and group['actual_compactions'] == 15 and group['all_agent_calls'] == 768
          and group['all_agent_actions'] == 229372 and group['postcompaction_calls'] == 551
          and group['postcompaction_actions'] == 150211 and group['original_capture_errors'] == 6,
          'Fixed actual TRAIN denominator/counts changed')
    check(not fidelity['full_semantic_fidelity_qualified']
          and fidelity['original_capture_error_count'] == 6
          and not stop['further_GPU_diagnostic_authorized'] and not stop['further_optimizer_authorized'],
          'Scientific stop or failure evidence changed')
    strict = audit['independently_recomputed_historical_strict_gate']
    check(strict['mean_gate_pass'] and not strict['max_gate_pass']
          and not strict['strict_actor_learner_parity_passed'], 'Historical strict gate changed')
    adapter = Path(cycle['actual_checked_export']['path']) / 'adapter_model.safetensors'
    check(adapter.is_file() and adapter.stat().st_size == 87687544, 'Exported engineering adapter absent')
    adapter_manifest = load_pinned(adapter.parent / 'adapter_manifest.json',
        cycle['actual_checked_export']['files_sha256']['adapter_manifest.json'], pins)
    check(adapter_manifest['safetensors_file_sha256'] == cycle['actual_checked_export']['adapter_file_sha256']
          and adapter_manifest['tensor_sha256'] == cycle['actual_checked_export']['adapter_tensor_sha256'],
          'Exported adapter manifest differs')
    now = datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(DEADLINE.replace('Z', '+00:00'))
    check(now > deadline, 'Original missed-deadline anchor changed')
    candidate_cost = cost['counterfactual_replay_cost_scenarios']
    model_sha = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
    check(model_sha in cycle['original_update_owner']['cmdline'], 'Original base model anchor absent')
    return {
        'kind': 'final_feasible_ReSum_transfer_assessment_v1', 'status': 'complete_feasible_assessment_current_recipe_unqualified',
        'sealed_at_utc': now.isoformat(), 'CPU_only': True, 'new_GPU_HTTP_Docker_service_lease_actions': False,
        'full_feasible_assessment_complete': True, 'successful_canonical_ReSum_training_reproduction': False,
        'original_ten_hour_deadline_met': False, 'original_deadline_utc': DEADLINE,
        'deadline_reset_or_extension_claimed': False, 'seal_seconds_after_original_deadline': (now - deadline).total_seconds(),
        'model': {'path': str(ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'), 'sha256': model_sha,
                  'base_rehashed_by_this_report': False, 'prior_full_hash_and_unchanged_identity_proof_reused': True,
                  'frozen_base': True, 'LoRA_rank': 32, 'LoRA_alpha': 64, 'adapter_dtype': 'bfloat16', 'K': 6,
                  'combined_context_ceiling': 32768},
        'actual_engineering': {
            'backward': {k: backward[k] for k in ('combined_tokens', 'prompt_tokens', 'action_tokens',
                'maximum_forward_backward_cycle_seconds', 'maximum_load_and_total_seconds',
                'actual_cgroup_host_peak_GiB', 'all_adapter_gradients_finite', 'frozen_base_parameters_with_grad',
                'frozen_base_sentinels_unchanged', 'scope')},
            'balanced_serving': {k: capacity[k] for k in ('input_tokens', 'output_tokens', 'combined_tokens',
                'elapsed_seconds', 'all16384_HTTP_worker_native_token_and_selected_score_rows_verified', 'scope')},
            'genuine_update_export_resume': {'segments': cycle['segments'], 'actions': cycle['actions'],
                'optimizer_steps': 1, 'maximum_update_backward_seconds': max(r['backward_seconds'] for r in cycle['actual_update_ranks']),
                'maximum_restore_seconds': max(r['elapsed_seconds'] for r in cycle['actual_restore_ranks']),
                'all6_AdamW_CPU_CUDA_RNG_step1_exact': cycle['actual_all6_saved_optimizer_step1_and_RNG_exact'],
                'extra_restore_optimizer_steps': 0, 'evaluation_scope': cycle['evaluation_scope'],
                'old_training_group_compactions': inventory['genuine_K6_inputs']['accepted_compactions'],
                'adapter_path': str(adapter), 'adapter_file_sha256': cycle['actual_checked_export']['adapter_file_sha256'],
                'adapter_tensor_sha256': cycle['actual_checked_export']['adapter_tensor_sha256'],
                'adapter_file_rehashed_by_this_report': False, 'previous_export_hash_and_current_size_reused': True},
            'parallel_serving_requests': neutral['request_count'],
            'selected_adapter_A_B_comparison_instances': neutral['selected_A_B_comparison_instances'],
            'exact_native_finiteprecision_derivative_proved': False,
            'native_Marlin_norm_forward_and_dense_Torch_VJP_surrogates': True},
        'scientific_blockers': {'historical_raw_actor_learner_strict_gate': strict,
            'summary_semantic_fidelity_qualified': False,
            'factual_summary_defects': fidelity['manual_factual_conclusion'],
            'new_all6_ordinary_learner_scores': cost['scientific_failures']['new_all6_ordinary_learner_scores'],
            'new_all6_postcompaction_learner_scores': cost['scientific_failures']['new_all6_postcompaction_learner_scores'],
            'fresh_factory26_full32768_backward_or_numerical_qualification': False,
            'heldout_learning_or_population_gain_proved': False},
        'actual_genuine_compacting_TRAIN_group': group,
        'all6_structural_provenance': {'status': 'pass', 'source_pins_rejoined': 284994,
            'terminal_binding_proof': str(LAB / 'reports/long32k_train_K6_all6_CPU_binding_parent_actual_terminal_v1.json'),
            'recovered_evidence': binding['actual_output'], 'huge_source_graph_rehashed_by_this_report': False,
            'coverage': fidelity['structural_source_evidence'], 'actor_tool_stdout_clipping': fidelity['tool_output_clipping'],
            'original_capture_errors_preserved': True,
            'capture_failure_root_cause': 'Frozen samplerV1 rejected HTTP tool_calls with native LENGTH; unchanged reviewed samplerV2 recovered exact original saved HTTP/native records on CPU without GPU reruns.'},
        'validation_update_pilot': {'protocol': pilot['protocol'], 'totals': pilot['totals'],
            'descriptive_pairs': pilot['descriptive_pairs'], 'interpretation': pilot['interpretation'],
            'current_roles': 'Both tasks current VALIDATION; no unseen TEST opened.'},
        'controlled_comparison': {k: controlled[k] for k in ('planned_cells', 'terminal_cells', 'pending_cells',
            'paired_triplets', 'per_arm_totals', 'per_panel_controller_wall_seconds', 'comparison_limits',
            'all_terminal_HTTP_cost_captures_complete', 'controlled_task19_manual_fidelity')},
        'controlled_episode_accounting': [{k: row[k] for k in ('task_number', 'instance_id', 'arm', 'status',
            'qualified_resolved', 'failed_cell_counted', 'episode_elapsed_seconds', 'accepted_compactions',
            'current_contract_role', 'legacy_development_exposed')} for row in controlled['records']],
        'historical_context': {'smoke_resolved_by_arm': inventory['controlled_inference_smoke']['resolved_by_arm'],
            'smoke_episodes': 24, 'smoke_interpretation': 'Confounded hardware/load/trajectories; descriptive only.',
            'broader_planned_episodes': 288, 'broader_complete_episodes': 60,
            'broader_complete_three_arm_triplets': 0,
            'historical_inventory_is_not_current_terminal_state': True},
        'paper_transfer_scope': inventory['paper_and_transfer_scope'],
        'additional_replay_not_executed': {'one_candidate_optimistic_scenario_hours':
                candidate_cost['actual_all_six_older_world3_optimistic_scenario']['complete_candidate_plus_one_load_seconds'] / 3600,
            'one_candidate_current_factory25_proxy_hours': candidate_cost['actual_all_six_current_proxy_complete_positive_seconds'] / 3600,
            'two_full_arm_current_proxy_hours': candidate_cost['actual_all_six_current_proxy_two_full_arm_seconds'] / 3600,
            'classification': candidate_cost['classification'], 'further_GPU_diagnostic_or_optimizer_admitted': False,
            'reason': stop['reason']},
        'cost_scope': 'Measured operation/episode/controller seconds and HTTP token counts including compactors. Whole-campaign GPU duty cycle, monetary cost and energy were not measured. Do not add overlapping group times into wall time.',
        'captured_parallel_execution': {'utc': parallel['created_at'], 'owned_live_jobs': [j['id'] for j in parallel['jobs']],
            'scope': 'One exact captured simultaneous collection/comparison ownership ledger; not whole-campaign GPU utilization.',
            'path': str(ROOT / 'workstation_campaign/current_parallel_dispatch_v39.json')},
        'saved_GPU_utilization_snapshot_readout': {
            'per_recording': utilization['per_recording'], 'interpretation': utilization['interpretation'],
            'whole_campaign_duty_cycle_measured': False,
            'scope': 'Arithmetic means of captured instantaneous GPU utilization samples; not whole-campaign duty cycle, GPU energy or money.'},
        'recommendation': 'Use the untrained checkpoint with explicit 32768 combined ceiling and recent-history retention as the working fallback. Retain the engineering adapter and resume artifacts for development, without recommending a qualified learned policy. Current strict policy mismatch and factual summary defects block compliant ReSum training; no hardware-independent or mathematical impossibility is claimed.',
        'suggested_basic_fallback_launcher': {
            'command': f'{ROOT}/benchmarks/.venv/bin/python {ROOT}/benchmarks/serve_model.py gemma-4-31b-it-qat-w4a16-ct --max-model-len 32768 --gpus 0,1,5 --parallel 3 --parallel-mode pp --gpu-memory-utilization 0.75 --max-num-seqs 1 --language-model-only --raw-logprobs',
            'classification': 'Root inspected existing CLI; this suggested basic launch was not newly GPU-qualified. The verified lab actor has additional pinned native norm/compile controls. Generic launcher defaults 262144, so explicit 32768 is essential.'},
        'future_positive_qualification_requirements': ['Faithful summaries with source-backed failed/pending tool facts.',
            'Complete ordinary and postcompaction actor/learner behavior-policy agreement under exact sampling controls.',
            'Selected-math actual 32768 backward with derivative semantics made explicit, followed by strict-gated K6 update/export/fresh resume.',
            'Prespecified heldout quality and complete-cycle cost evidence; no outcome-selected replacement tasks.'],
        'owned_campaign_cleanup': cleanup,
        'source_evidence': pins,
        'builder': {'path': str(Path(__file__)), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'recompute_command': f'/usr/bin/python3 {Path(__file__)} --controlled-sha {controlled_sha} --cleanup-sha {cleanup_sha} --utilization-sha {utilization_sha}',
        'output_policy': 'Final JSON and Markdown are create-only; recomputation without --write-reports writes no files.'}


def link(relative, label):
    return f'[{label}]({LAB / relative})'


def markdown(r):
    e, c, train = r['actual_engineering'], r['controlled_comparison'], r['actual_genuine_compacting_TRAIN_group']
    strict = r['scientific_blockers']['historical_raw_actor_learner_strict_gate']
    lines = ['# Final feasible ReSum transfer assessment', '',
        '**The bounded assessment is complete. A compliant learned ReSum policy is not qualified. The original ten-hour deadline was missed.**', '',
        'The workstation passed actual 32,768-token backward and a genuine six-rollout update/export/fresh-resume cycle. The present training recipe fails strict actor/learner policy agreement and factual summary fidelity. The working fallback is the untrained checkpoint with 32,768 combined tokens and recent-history retention.', '',
        '## Verified engineering results', '',
        '| Check | Actual result | Measured time |', '|---|---|---:|',
        f"| Full-model backward, all six GPUs |16,384 prompt +16,384 action tokens; finite adapter gradients; frozen base unchanged |{e['backward']['maximum_forward_backward_cycle_seconds']:.2f}s |",
        f"| Current actor balanced serving |16,384 input +16,384 output; all selected HTTP/native scores joined |{e['balanced_serving']['elapsed_seconds']:.2f}s |",
        f"| Genuine K6 update/export |130 calls /44,754 actions; exactly 1 AdamW step; rank 32 BF16 adapter |{e['genuine_update_export_resume']['maximum_update_backward_seconds']/60:.2f}min backward |",
        f"| Fresh all-six resume |Exact AdamW step 1 and CPU/CUDA RNG; zero further updates; 216 first-segment action scores bitwise equal |{e['genuine_update_export_resume']['maximum_restore_seconds']:.2f}s |", '',
        f"Full32k backward peaked at {e['backward']['actual_cgroup_host_peak_GiB']:.2f} GiB host cgroup memory. Native Marlin and norm forwards use local dense/Torch gradient surrogates; an exact finite-precision native derivative is unproved. Eight neutral serving requests verified 48 selected adapter A/B comparisons; this does not prove every resident weight or learner density.", '',
        f"Engineering export: [adapter_model.safetensors]({e['genuine_update_export_resume']['adapter_path']}). Its immutable file SHA256 is `{e['genuine_update_export_resume']['adapter_file_sha256']}`. Keep it as a development artifact; improved task quality is unproved.", '',
        '## Fixed controlled comparison', '',
        'All 18 original cells reached terminal states across six task triplets on the same three 4090 actor, with matching reset receipts and rotated arm order. These historically exposed tasks comprise five current TRAIN tasks and one VALIDATION task; no unseen TEST was opened. Failures remain in the denominator.', '',
        '| Canonical task | Role | append262k | recent32k | summary32k |', '|---|---|---|---|---|']
    for task in c['paired_triplets']:
        def result(arm):
            status = task['paired_execution_status'][arm]
            return status if status in ('error', 'timeout') else ('resolved' if task['paired_resolution'][arm] else 'unresolved')
        lines.append(f"|#{task['task_number']} {task['instance_id']} |{task['current_contract_role']} |" + ' |'.join(result(a) for a in ARMS) + ' |')
    lines += ['', '### Descriptive quality/cost tradeoff', '',
        '| Arm | Resolved /6 | Episode minutes | HTTP prompt tokens | HTTP output tokens | Compactions | Competition32k ceiling |',
        '|---|---:|---:|---:|---:|---:|---|']
    for arm in ARMS:
        total = c['per_arm_totals'][arm]
        roles = total['HTTP_roles'].values()
        lines.append(f"|{arm} |{total['resolved']}/6 |{total['episode_seconds']/60:.2f} |{sum(x['prompt_tokens'] for x in roles):,} |{sum(x['completion_tokens'] for x in roles):,} |{total['accepted_compactions']} |{'No' if arm == 'append262k' else 'Observed requests within ceiling'} |")
    lines += ['', 'Prompt/output totals include every captured compactor request. This is a descriptive tradeoff table; a reliable learned-policy Pareto set is not established. Task #30 fastapi_14459 resolved with append262k in 58 agent calls; both 32k arms remained unresolved after 60. The larger append allowance is research-only and the difference does not prove a causal context effect. Uncompacted summary arms provide no summary-mechanism evidence.', '',
        'Identical seeds do not keep sampled trajectories paired after prompts diverge. Raw tool stdout/stderr ordering on#3 and function-address strings on#4 produced variation before compaction. The sample is small, fixed and nonrandom;18 cells are six tasks, with no population, causal or learning-gain claim.', '',
        '## Genuine compaction and remaining scientific gates', '',
        f"Six independently reset TRAIN attempts on #19 rich_4070 produced rewards `{train['rewards']}`: 1/6 resolved, 15 committed summaries, 768 agent calls / 229,372 action tokens, plus 30 frozen-compactor calls ({train['actual_HTTP_requests']} HTTP requests total). Collection wall time was {train['controller_wall_seconds']/60:.2f} minutes. Exact all-six CPU recovery and 284,994 source/native/action pins bound every ordinary call and 551 postcompaction calls / 150,211 actions.", '',
        'The original collector recorded six capture ERRORs because its samplerV1 rejected HTTP tool-call responses with native LENGTH termination. Unchanged reviewed samplerV2 recovered original saved evidence on CPU without rerunning GPUs; the original errors remain. Public verifier rewards are separately preserved. Actor-visible tool stdout is clipped to the first/last 5,000 characters when over 10,000; elided stdout is outside the source coverage.', '',
        f"**Policy agreement fails:** historical 130-call / 44,754-action mean absolute log-probability error {strict['mean_abs_error_cpu_fsum']:.8f} passes the 0.02 mean limit, but maximum {strict['max_abs_error']:.6f} exceeds 0.10; 834 actions exceed that maximum limit. The old updated group had zero compactions. The new all-six ordinary and postcompaction learner scores were not evaluated; structural capture joins do not supply that numerical proof.", '',
        '**Summary fidelity fails:** actual summaries sometimes turn attempted or textually inspected edits into Completed/Verified claims, omit destructive rewrite/restoration failures, or describe current file state from unexecuted script comments. Other summaries retained genuine failed checks. These findings disqualify faithful training signal; they do not establish that a summary caused any task failure.', '',
        'Two fixed VALIDATION task pairs comparing base and the engineering update resolved 0/4 at 24 agent steps, with zero compactions. They demonstrate no heldout success improvement. Historical 24-cell smoke outcomes and the incomplete 60/288 broader sweep remain contextual evidence: hardware/load/trajectory confounds and zero completed three-arm triplets in the latter prevent a paired-gain conclusion.', '',
        '## Time, parallelism and stop decision', '',
        f"Measured expensive dependencies explain much of the elapsed work: one actual 32k forward/backward took {e['backward']['maximum_forward_backward_cycle_seconds']/60:.2f} minutes, the K6 update backward took {e['genuine_update_export_resume']['maximum_update_backward_seconds']/60:.2f} minutes, and the six long TRAIN episodes took {train['controller_wall_seconds']/60:.2f} minutes. Each episode depends on the previous model response and tool result. Separate 5090 collection and 4090 comparisons ran concurrently; this does not establish a whole-campaign utilization percentage.", '',
        f"Controlled panel controller walls were {', '.join(f'P{k}: {v/60:.2f}min' for k,v in c['per_panel_controller_wall_seconds'].items())}; these are sequential panels and overlap other work. Whole-campaign GPU duty cycle, currency cost and energy were not measured.", '',
        '### Saved GPU utilization snapshots', '',
        '| Recording | Recorded UTC window | Samples | 5090[0,1,5] point mean % | 4090[2,3,4] point mean % |',
        '|---|---|---:|---:|---:|']
    for name, recording in r['saved_GPU_utilization_snapshot_readout']['per_recording'].items():
        means = [recording['per_group'][group]['arithmetic_mean_GPU_utilization_percent'] for group in ('5090', '4090')]
        value = lambda number: 'unavailable' if number is None else f'{number:.2f}'
        lines.append(f"|{Path(name).name} |{recording['first_utc']} to {recording['last_utc']} |{recording['sample_count']} |{value(means[0])} |{value(means[1])} |")
    lines += ['', 'These are arithmetic means of instantaneous utilization points within each saved recording. They do not measure whole-campaign duty cycle, useful-work efficiency or GPU energy. Recording windows may overlap; do not combine their means as independent campaign samples.', '',
        f"A complete extra 551-call postcompaction replay was not dispatched. Saved planning scenarios estimate {r['additional_replay_not_executed']['one_candidate_optimistic_scenario_hours']:.2f}–{r['additional_replay_not_executed']['one_candidate_current_factory25_proxy_hours']:.2f} hours for one candidate and {r['additional_replay_not_executed']['two_full_arm_current_proxy_hours']:.2f} hours for two full arms. These use different measured backend/world-size anchors and are neither calibrated bounds nor fresh candidate26 timings. Such a replay cannot remove the confirmed summary defect, so the final stop decision admits no further optimizer or GPU diagnostic.", '',
        '## Recommendation and reproducibility', '',
        'Use the untrained base with an explicit 32768 combined ceiling, dynamic output reservation (`min(requested_output, 32768 - actual_prompt_tokens)`) and recent-history retention. The observed recent32k requests and current balanced serving boundary are verified. No compliant learned policy is recommended. Future positive qualification requires faithful summaries, complete ordinary/postcompaction behavior-policy agreement, selected-math full32k backward and strict-gated update/export/fresh resume, then prespecified heldout quality/cost evidence.', '',
        f"Suggested basic launcher: `{r['suggested_basic_fallback_launcher']['command']}`. This existing CLI was inspected, but this basic command was not newly GPU-qualified; the verified lab actor includes additional pinned native norm/compile controls. The generic launcher's default is 262144, so the explicit 32768 override is essential. Recent-history retention and output reservation are runner settings, not established by this server command alone.", '',
        'This is a Gemma/SWE transfer, not a literal paper reproduction. The paper uses K8, learning rate 2e-6, batch 64 and 4 epochs, with a 32k whole-rollout budget; this local engineering cycle uses K6, rank 32 and learning rate 1e-5 with 32k per-call segments. See the [primary paper](https://arxiv.org/html/2509.13313#A4.SS2).', '',
        f"Exact owned services, workers, containers, temporary directories, runtime amendments and leases are closed according to {link('reports/root_all_owned_campaign_terminal_cleanup_v1.json', 'the final cleanup proof')}. Unrelated GPU6 is preserved. The original deadline `{DEADLINE}` was missed; it was not reset.", '',
        'Evidence:', '',
        f"- {link('reports/final_feasible_ReSum_transfer_assessment_v1.json', 'Machine-readable final assessment')} includes pinned bounded summaries, all 18 outcomes and scope limits.",
        f"- {link('reports/controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json', 'Independent all18 CPU assessment')} includes actual HTTP/context/reset joins and per-arm cost.",
        f"- {link('reports/summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1.json', 'All6 source-backed summary fidelity assessment')} preserves factual failures.",
        f"- {link('reports/recovered_TRAIN_K6_actual_count_replay_cost_decision_CPU_v1.json', 'Actual-count measured-cost decision')} separates timing observations from unexecuted scenarios.", '',
        f"- {link('reports/final_parallel_GPU_snapshot_CPU_readout_v1.json', 'Saved GPU snapshot readout')} gives recording windows and point-sample statistics.", '',
        f"CPU recomputation, without new GPU work or file writes: `{r['recompute_command']}`. Append `--write-reports` only in a fresh output version; the current outputs are create-only. Full source closures were already verified and are not exhaustively rehashed by this assembler.", '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled-sha', required=True)
    parser.add_argument('--cleanup-sha', required=True)
    parser.add_argument('--utilization-sha', required=True)
    parser.add_argument('--write-reports', action='store_true')
    args = parser.parse_args()
    for sha in (args.controlled_sha, args.cleanup_sha, args.utilization_sha):
        check(len(sha) == 64 and all(c in '0123456789abcdef' for c in sha), 'Expected actual final SHA256 required')
    if args.write_reports:
        check(not OUT.with_suffix('.json').exists() and not OUT.with_suffix('.md').exists(), 'Final outputs already sealed')
    report = build(args.controlled_sha, args.cleanup_sha, args.utilization_sha)
    rendered = markdown(report)
    if args.write_reports:
        with OUT.with_suffix('.json').open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        with OUT.with_suffix('.md').open('x') as stream:
            stream.write(rendered)
    print(json.dumps({k: report[k] for k in ('status', 'full_feasible_assessment_complete',
        'successful_canonical_ReSum_training_reproduction', 'original_ten_hour_deadline_met')}, sort_keys=True))


if __name__ == '__main__':
    main()

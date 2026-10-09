#!/usr/bin/env python3
"""Bounded source/retained-summary review; never imports an actor or framework."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FILES = {
    'packet': HERE / 'e2b-grpo-eight-request-resume-20261008-packet-v1.json',
    'original_witness': HERE / 'e2b_chat_sampler_witness_v1.py',
    'committed_witness': HERE / 'e2b_reboot_committed_sampler_resume_20261008.py',
    'diagnostic_witness': HERE / 'e2b_batched_sampler_observer_resume_20261008.py',
    'original_validator': HERE / 'e2b-grpo-full-cycle-entry-v5.py',
    'offpolicy_core': HERE / 'e2b_offpolicy_cycle_core_v1.py',
    'offpolicy_core_v2': HERE / 'e2b_offpolicy_cycle_core_v2.py',
    'committed_admission': HERE / 'e2b_reboot_committed_admission_resume_20261008.py',
    'chat_capture': HERE / 'e2b_chat_capture_v1.py',
    'terminal_observer': HERE / 'e2b_actor_chat_entry_v1.py',
    'native_sampler': ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/sample/sampler.py',
    'native_topk': ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/sample/ops/topk_topp_sampler.py',
    'actor_screen': HERE / 'e2b-observer-actor-screen-readout-resume-20261008-result-v3.json',
    'profile': HERE / 'e2b-decode-profile-exploratory-readout-resume-20261008-result-v1.json',
    'profile_failure': HERE / 'e2b-decode-profile-readout-resume-20261008-result-v1.json',
    'graph_actor_qualification': HERE / 'e2b-decode-graph-actor-readout-resume-20261008-result-v2.json',
}


def review():
    began = time.monotonic()
    texts = {name: path.read_text() for name, path in FILES.items()}
    checks = []
    evidence = []

    def check(name, condition):
        if not condition:
            raise ValueError(name)
        checks.append(name)

    def source(name, fragment, consequence):
        check(name + ':' + fragment[:60], fragment in texts[name])
        line = texts[name][:texts[name].index(fragment)].count('\n') + 1
        evidence.append({'path': str(FILES[name]), 'line': line,
                         'fragment': fragment, 'consequence': consequence})

    source('original_witness', 'tensor.detach().contiguous().cpu()', 'Every tensor_sha copies a full represented row to host before SHA256.')
    witness_tree = ast.parse(texts['original_witness'])
    functions = {node.name: node for node in ast.walk(witness_tree) if isinstance(node, ast.FunctionDef)}
    for name in ('observe_step', 'penalty_forward'):
        count = sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'tensor_sha' for node in ast.walk(functions[name]))
        check(name + ' has exactly two fullrow SHA calls', count == 2)
    source('original_witness', 'capture=legacy();original=None;error=None', 'Original path source-verifies and re-executes the legacy module for each sampled call.')
    source('original_witness', 'selected=torch.log_softmax(raw_logits,-1)[0,sampled_id].item()', 'Observer performs an additional independent FP32 log-softmax beyond native raw_logprobs.')
    source('committed_witness', 'code, SOURCE_SEAMS = module_source()', 'Current CommittedCycleWitness privately executes the original fullhash body; its seams only add committed/discarded accounting.')
    source('diagnostic_witness', "if arm!='original':", 'Original diagnostic arm retains original committed body; caching and batching are separate arms.')
    source('diagnostic_witness', "'full_vocab_D2H_bytes':4*262144*4", 'Batching retains all four immutable row transfers and hashes; it does not reduce logical D2H bytes.')
    source('original_validator', "len(step['raw_FP32_logits_sha256'])==64", 'Current production admission mandates actual fullrow hash evidence on every committed action.')
    source('original_validator', "branch['before_sha256']==branch['after_sha256']", 'Current production admission also mandates actual penalty-boundary row hashes.')
    source('offpolicy_core', 'return _private().validate_observed_density(**kwargs)', 'Declared offpolicy objective retains original density validator.')
    source('offpolicy_core_v2', "'export_actor_adapter','full_cycle','expected_actor_shapes','validate_observed_density')", 'V2 exports the same source-bound density facade.')
    source('committed_admission', 'value.validate_observed_density = checked_density', 'Production facade adds committed accounting before original density admission.')
    source('chat_capture', 'self.core.validate_observed_density(witness=witness', 'Admission occurs in captured acting HTTP path before response is returned to the caller.')
    source('native_sampler', 'raw_logprobs = self.compute_logprobs(logits)', 'Native raw scores are computed before processors and sampling.')
    source('native_sampler', 'return logits.log_softmax(dim=-1, dtype=torch.float32)', 'Source-bound original raw score computation already supplies FP32 log-softmax.')
    source('native_sampler', 'token_logprobs = logprobs.gather(-1, token_ids)', 'Native output contains the actual selected score; q need not be recomputed or substituted.')
    source('native_sampler', 'sampled, processed_logprobs = self.sample(logits, sampling_metadata)', 'Original sampling and RNG path must remain a single unchanged call.')
    source('native_topk', 'if p is None and k is None:', 'Only actual neutral TopK/TopP metadata permits unchanged full distribution; configured neutrality alone is insufficient.')
    packet = json.loads(texts['packet'])
    actor = json.loads(texts['actor_screen'])
    profile_doc = json.loads(texts['profile'])
    profile = profile_doc['summary']
    check('packet explicitly offpolicy', packet['optimization_protocol'] == 'prospective_actual_q_clipped_token_surrogate_v1')
    check('old onpolicy failure retained', packet['qualification']['original_two_chat_correspondence_status'] == 'FAILED_UNCHANGED')
    check('actor-only diagnostics unqualified for performance and fullcycle', actor['performance_qualified'] is False and actor['whole_cycle_qualified'] is False)
    check('all diagnostic arms actual tokens and q exact', actor['committed_token_ids_exact_across_arms'] and actor['committed_q_exact_across_arms'] and actor['represented_raw_vocab_rows_exact_across_arms'])
    check('profile remains exploratory and not full actor qualified', profile_doc['full_actor_sampler_qualified'] is False and profile_doc['performance_qualified'] is False)
    count = profile['recorded_worker_execution_count']
    copies = [entry for entry in profile['copies_and_memsets'] if entry['category'] == 'gpu_memcpy' and entry['name'].startswith('Memcpy DtoH') and entry['bytes_per_event'] == 1048576]
    check('four fullrow profile copies per execution', len(copies) == 1 and copies[0]['count'] == 4 * count == 64)
    check('340 calls retain same four fullrows', all(arm['all_actual_sampled_calls'] == 340 and arm['logical_full_vocab_D2H_bytes'] == 340 * 4 * 262144 * 4 for arm in actor['arms']))
    check('no framework imported', not any(name == 'torch' or name.startswith(('vllm', 'transformers')) for name in sys.modules))
    return {
        'schema': 'e2b_grpo_observer_overhead_source_feasibility_v1',
        'status': 'NEW_COMPACT_AUDIT_CONTRACT_FEASIBLE_SOURCE_ONLY',
        'dispatch_admitted': False,
        'performance_qualified': False, 'whole_cycle_qualified': False,
        'quality_qualified': False, 'automatic_promotion': False,
        'source_sha256': {str(path): hashlib.sha256(texts[name].encode()).hexdigest() for name, path in FILES.items()},
        'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_evidence': evidence,
        'central_finding': 'Four full-vocabulary CPU hashes are on the current original committed-observer training path. They were not introduced by ObserverScreenWitness. Removing these fields silently would violate the existing density contract, not merely disable diagnostic telemetry.',
        'mandatory_unchanged_recipe_evidence': [
            'All actual committed and discarded sampler calls, native discard mask predicate checked before/after, gap-free call indices, actual native selected token and q, finite q<=0, prompt/request/seed/current-LoRA/owner binding.',
            'Actual neutral sampler metadata, loaded processor presence, immutable raw-to-actual-TopK full bit equality, penalty call/early-return identity and unchanged represented values, every active/forbidden processor guard.',
            'Actual original unmodified sampler invocation and RNG, natural terminal before tool/parser transformations, original prompt/action IDs and API q correspondence, method restoration and actor closure.',
            'Original K6 task/tool/grader, interval masks/denominators, popstd advantages, .2 clipped actual p_theta/q surrogate and KL0, genuine useful-gradient or honest zero-skip, exported/restored learner and actor routes.',
        ],
        'current_audit_only_representation_costs': [
            'Four immutable FP32 vocabulary rows copied to CPU and SHA256 per sampled call; the current validator explicitly requires their hashes.',
            'Per-call legacy source read/hash/module execution, repeated static/source metadata construction, scalar transfers and Python checks.',
            'Independent observer log_softmax duplicates the installed native compute_logprobs operation; reusing its actual output needs a new passive source-bound interception and qualification.',
            'ObserverScreenWitness adds arm selection and host timing for batching. Its original arm retains these preexisting costs; batching changes transfer grouping but not bytes.',
        ],
        'retained_measurements': {
            'profile_scope': profile_doc['scope'],
            'profile_executions': count,
            'profile_kernel_duration_sum_us': profile['kernel_duration_sum_us'],
            'profile_kernel_sum_ms_per_execution': profile['kernel_duration_sum_us'] / count / 1000,
            'profile_execute_annotation_mean_ms': sum(item['duration_us'] for item in profile['actual_worker_execution_annotations']) / count / 1000,
            'profile_fourrow_D2H_duration_sum_us': copies[0]['duration_us'],
            'profile_fourrow_D2H_us_per_execution': copies[0]['duration_us'] / count,
            'actor_scope': actor['scope'],
            'arms': [{**arm, 'HTTP_ms_per_committed_action_diagnostic': arm['HTTP_wall_seconds_diagnostic'] * 1000 / arm['committed_actions']} for arm in actor['arms']],
            'wire_bytes_per_actual_call': 4194304,
            'wire_bytes_for_340_calls': 1426063360,
            'possible_removed_fullrow_wire_bytes_for_340_calls': 1426063360,
            'prediction_is_gain': False,
            'timing_limitations': [
                'Kernel duration sums, memcpy events, CPU execute annotations and HTTP wall time are different scopes; their difference is not measured observer overhead.',
                'The profile used Kineto and failed the original 64MiB trace gate before complete sampler proof; it is exploratory.',
                'Three observer arms ran once in fixed order on one resident actor with prefix resets. Their HTTP times do not establish a controlled speed gain.',
                'The batched callback total 0.6666814579511993s includes its transfer/wait/hash callback, not all observer work. No comparable original callback duration was measured.',
                'Fullrow bytes are known from source plus retained trace, not an inferred PCIe utilization ceiling or wholecycle bottleneck proof.',
            ],
        },
        'preferred_prospective_design': {
            'identity': 'NEW explicitly versioned compact observed-neutral density audit; old e2b_observed_neutral_distribution_v2 remains unchanged and cannot be claimed for missing SHA fields.',
            'preserve_sampling': 'Pass original args/kwargs to each native sampler/processor exactly once; retain original static/bound descriptors and restore them. Do not modify logits, sampler return, RNG, configured raw_logprobs, temperature, model, head or LoRA.',
            'every_action_checks': 'Retain immutable GPU raw/TopK/penalty snapshots at original logical boundaries and GPU bitwise fullrow comparisons, actual neutral metadata and no-penalty return identity. Record actual native selected token/q and source-bound native raw compute_logprobs/gather path. Preserve all actual committed/discarded rows and terminal proof. A selected-q check alone cannot qualify a full distribution.',
            'CPU_transfer': 'Move only source-bound scalar selected IDs/q and aggregate GPU bit predicates, plus existing metadata/commit/terminal records, to host. A bounded preallocated result buffer can defer scalar collection to quiet take-RPC; it must reject the complete group before returning a validated acting response or starting learner update. No fabricated row hashes.',
            'qualification_calls': 'Prospectively choose the first chat of the fixed seed731731 and its first32 actual sampler calls, including discarded calls; retain all four CPU hashes there as a bounded qualification cohort. Compare to the retained full observer on same prompt/head/LoRA. Every later action still receives full GPU equality checks; hashes are not a sampled replacement for density checks.',
            'raw_q': 'Use the actual original native SamplerOutput selected raw logprob and bind it to observed native compute_logprobs/gather result; retain independent recomputation only on the prespecified qualification cohort. Never substitute learner p0 or p_theta for q.',
            'source_seams': 'Append-only observer + capture/core density facade for new witness schema and identity; original group/objective/state functions unchanged. Private source forks and exact inverse proofs are required. Caching source-verified pure legacy module/constant metadata is independently separable.',
            'open_runtime_risks': [
                'GPU bitwise comparison, immutable snapshots and scalar collection still cost bandwidth, launches and synchronization; savings cannot be inferred from removed host bytes.',
                'Passive native compute_logprobs interception must preserve static descriptor semantics, all calling conventions, original method restoration and actual per-call routing.',
                'Deferred fail flags must bind every call and fail the group before response validation/tool use/learner update; density failures cannot be hidden by later good calls.',
                'Current old core/source identities reject compact fields. New audit contract must be explicitly reviewed/admitted before production use.',
            ],
        },
        'alternative': 'Compute fullrow SHA256 on GPU and transfer four32byte hashes to preserve current fields. This retains old evidence layout but requires a new proven SHA kernel and immutable-boundary/source binding; launch/reduction cost and speed are unmeasured. It is a larger first implementation than native GPU equality plus an explicit compact schema.',
        'next_bounded_decision': {
            'choice': 'Root steering after graph actor qualification: prepare original eight-step/K6 fullcycle with the proven graph1 route and unchanged four-row committed observer. Keep compact witness an independent future audit-contract experiment; do not batch it with the earned graph effect.',
            'graph_qualification': {'path': str(FILES['graph_actor_qualification']), 'sha256': hashlib.sha256(texts['graph_actor_qualification'].encode()).hexdigest(), 'scope': 'Actor-only samebound prompt/seed/LoRA; all340 selected tokens/q/four-row hashes/RNG/terminal exact,339 native FULL replays and one eager prefill. Root assessed this before the feasibility decision. No wholecycle/performance/quality inheritance.'},
            'graph_fullcycle_next': 'Append a production-compatible five-argument begin RPC class around the already qualified graph observer (actor diagnostic class expects a sixth observer-arm argument). Preserve original current fullhash checks on every action, original fullcycle collector and eight-request cap, p_theta/q/normalization/clip/native head/export/restore. Root controls fresh graphics epoch, lease, actor/learner lifetimes and queue admission. Actors must close before learner starts; retain every attempt and all phase receipts, including honest zero-variance skip.',
            'actor_qualification': 'Fresh serial fullhash-control and compact-candidate on same frozen 50-nonzero LoRA/current FP32 head/prompt/seed731731/max512, unchanged eager path first. Require all actual token/q/RNG/commit/discard/terminal records exact when history matches, all GPU neutrality predicates true and32-call hash cohort exact. Existing graph replay is a separate factor; hold graph setting identical across arms.',
            'wholecycle_protocol': packet['optimization_protocol'],
            'wholecycle_rollout_budget': packet['rollout_budget'],
            'wholecycle_task': packet['task_id'],
            'wholecycle_seeds': packet['seeds'],
            'wholecycle_GPUs': packet['gpus'],
            'wholecycle_CPU_partition': {key: packet[key] for key in ('server_cores', 'learner_cores', 'collector_cores')},
            'wholecycle_parent_seconds_per_arm': packet['parent_timeout_seconds'],
            'performance_screen': 'Root prospectively declares matched full cycles using the same original budgets/initial adapter/learner state/cache regime/resources and genuine tool/grader. Include collect/tokenize/RPC/actor/tool/grader/update/export/reload/restore in raw wall and board energy. Keep actor0/learner2 and host allocation isolated from competing work during performance arms; no profiling. Stop clearly slower candidate after actor preflight before expensive wholecycle. Do not compare to earlier two-step or instrumentation-only HTTP times.',
            'required_outcome': 'No semantic/source/count/finite failures and unchanged original useful-gradient-or-honest-zero-skip behavior; controlled fullcycle time/energy evidence resolves overhead usefulness. No shortened rollout, synthetic rewards or automatic quality promotion.',
            'not_ready_for_dispatch': 'New compact implementation, schema, source proof, actor numerical/repeatability qualification and fresh source-bound controller/manifest remain required. This artifact is a feasibility decision, not a queued runnable GPU packet.',
        },
        'original_failures_retained': {
            'onpolicy_max_abs_limits': [0.02, 0.10],
            'onpolicy_correspondence': packet['qualification']['original_two_chat_correspondence_status'],
            'declared_offpolicy_protocol': packet['optimization_protocol'],
            'profile64MiB_failure': json.loads(texts['profile_failure'])['status'],
            'old_eight_step120s_failure': actor['old8step120s_failure_retained'],
            'q_substituted': False, 'tolerances_changed': False,
        },
        'CPU': {'affinity': sorted(os.sched_getaffinity(0)), 'max_threads': 2,
                'max_RAM_GiB': 2, 'max_seconds': 120, 'checks_pass': len(checks),
                'checks': checks, 'wall_seconds': time.monotonic() - began,
                'max_RSS_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                'frameworks_imported': False, 'GPU_jobs_launched': 0,
                'services_started': 0, 'full_fixture_or_raw_trace_loaded': False},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'default_off_source_review_only', 'GPU_jobs_launched': 0}))
        return
    if args.output is None or args.output.exists() or not 1 <= len(os.sched_getaffinity(0)) <= 2:
        raise ValueError('Fresh output and at most two inherited CPU cores required')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
    report = review()
    if report['CPU']['wall_seconds'] > 120:
        raise ValueError('Source review budget exceeded')
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'dispatch_admitted', 'CPU')}))


if __name__ == '__main__':
    main()

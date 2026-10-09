"""Bounded role/residency source evidence; no utilization or performance claim."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import time

import grpo31_TRAIN7_epoch2_postrun_guide_resume_20261008 as packet


def main():
    began = time.monotonic()
    packet.require(sorted(os.sched_getaffinity(0)) == [45], 'CPU45 tiny source-only task')
    links = packet.frozen()
    plan = packet.read(packet.output('admitted-plan-v4.json'))
    roles = {}
    for name, indices, pp, port in [('acting', [5], '1', 8081), ('summary', [2, 3, 4], '3', 8082)]:
        spec = plan['service_templates'][name]
        packet.require(packet.link(spec['path']) == spec, 'Frozen intended role template')
        value = packet.read(spec['path'])
        argv = value['actor_argv']
        packet.require(value['resource_request']['physical_gpu_indices'] == indices
            and value['resource_request']['ports'] == [port]
            and argv[argv.index('--pipeline-parallel-size') + 1] == pp
            and argv[argv.index('--max-num-seqs') + 1] == '1' and '--no-async-scheduling' in argv,
            'Exact physical role and one-sequence service configuration')
        roles[name] = {'template': spec, 'GPUs': indices, 'PP': int(pp), 'port': port,
            'max_num_seqs': 1, 'async_scheduling': False,
            'max_num_batched_tokens': int(argv[argv.index('--max-num-batched-tokens') + 1]),
            'resource_request': value['resource_request']}
    paths = [packet.ROOT / 'benchmarks/resum_context.py', packet.ROOT / 'benchmarks/run_one.py',
        packet.ROOT / 'grpo_workstation_lab/adapters/fresh_grounded_K6_capture_runner_v1.py',
        packet.ROOT / 'grpo_workstation_lab/adapters/fresh_grounded_K6_group_entry_v1.py',
        packet.HERE / 'grpo31_genuine_supervisor_resume_20261008.py',
        packet.HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008.py',
        packet.HERE / 'grpo31_SHARED_BASE_first_decision_resume_20261008.py',
        packet.HERE / 'grpo31_SHARED_BASE_first_decision_resume_20261008_v2.py']
    sources = {str(path): packet.link(path)['sha256'] for path in paths}
    context = packet.small_bytes(paths[0]).decode()
    packet.require(context.index('self._summarize_incremental(full, entries,', context.index('    def query('))
        < context.index('return self.model_query(working, max_tokens=max_tokens)', context.index('    def query(')),
        'Original SUMMARY work completes synchronously before next actor query')
    tiny_names = ['prior-partial-handoff.json', 'genuine-binding.json']
    metadata = {name: {'link': packet.link(packet.JOB / 'worker' / name),
        'value': packet.read(packet.JOB / 'worker' / name)} for name in tiny_names}
    episode = packet.ROOT / 'grpo_workstation_lab/experiments' / (plan['episode_id'] + 'ATTEMPT2')
    for name in ['attempt-lifetime-admission.json', 'actual-episode-properties.json']:
        metadata[name] = {'link': packet.link(episode / name), 'value': packet.read(episode / name)}
    shared_prefix = 'grpo31-shared-BASE-first-decision-resume-20261008'
    failure_path = packet.HERE / (shared_prefix + '-actual-failure-audit-and-v2-overlay-v1.json')
    failure = packet.read(failure_path)
    reconciliation_path = packet.HERE / (shared_prefix + '-owned-service-reconciliation-v1.json')
    reconciliation = packet.read(reconciliation_path)
    shared_job = packet.JOB.parent / 'grpo31_SHARED_BASE_PP1_SUMMARY_first_decision_resume_20261008_v1'
    receipt = packet.read(shared_job / 'receipt.json')
    packet.require(receipt['exit_code'] == 1 and failure['first_local_failure']['prior_error'] is None
        and 'pidfd_open' in failure['first_local_failure']['cleanup_error']
        and failure['actual_phase_values']['capacity']['combined_tokens'] == 32768
        and failure['actual_phase_values']['SUMMARY']['prompt_tokens'] == 30443
        and reconciliation['status'] == 'OWNED_SERVICE_DRAINED_AND_PRIVATE_TMP_RECONCILED'
        and reconciliation['cleanup']['terminal']['main_pid'] == 0
        and reconciliation['original_GPU_C1_and_results_unchanged'] is True,
        'Both diagnostic requests returned; original controller cleanup C1 remains retained after exact root reconciliation')
    phase = packet.JOB / 'worker/result.json'
    guide = packet.output('postrun-v5-CPU-latebinding-guide-v1.json')
    value = dict(schema='grpo31_TRAIN7_epoch2_role_wait_source_audit_v1',
        created_utc=datetime.now(timezone.utc).isoformat(), default_off=True, dispatch_admitted=False,
        generator=packet.link(Path(__file__)), postrun_guide=packet.link(guide), exact_GPU_admission=links,
        physical_roles=roles, source_sha256=sources, tiny_phase_metadata=metadata,
        mutable_phase_result={'path': str(phase), 'exists_at_snapshot': phase.exists(),
            'bytes_if_present': phase.stat().st_size if phase.exists() else None, 'read': False, 'hashed': False},
        source_findings=[
            {'path': str(paths[0]), 'line': 451, 'finding': 'ContextManager.query performs grounded SUMMARY compaction synchronously before next ACTING model_query at line552; source dependencies explain role waiting without measuring duration.'},
            {'path': str(paths[0]), 'line': 404, 'finding': 'SUMMARY chunks and retries call summary_query synchronously; later chunks depend on the prior validated memory.'},
            {'path': str(paths[1]), 'line': 302, 'finding': 'SUMMARY preserves original model/temperature/top_p/seed, sets thinkingFalse, omits agent logprob/extra_body, and keeps the original proposal max_tokens.'},
            {'path': str(paths[2]), 'line': 20, 'finding': 'Frozen summary classification and transport owner proofs are independent of endpoint uniqueness; same endpoint is source-feasible only with new explicit shared-owner authority.'},
            {'path': str(paths[3]), 'line': 149, 'finding': 'Actual entry calls one original run_attempt; current epoch supervisor sequentially admits the pending suffix under original full-lifetime margins, not concurrent independent episodes.'},
            {'path': str(paths[5]), 'line': 56, 'finding': 'Original stable epoch validator rejects equal physical role owners. Preserve that check; shared immutable BASE needs a separate schema/validator.'}],
        interpretation='GPU5 is ACTING; GPUs2–4 are SUMMARY. SUMMARY waits while the actor runs; ACTING waits during synchronous SUMMARY compaction. Current observed utilization is not a performance measurement or a hardware limit.',
        hypotheses=[
            {'candidate': 'One immutable BASE PP1 physical engine for both original roles',
             'mechanism': 'Current original request flow is sequential and both aliases resolve to the same zero-adapter BASE checkpoint. Sharing could remove three duplicate resident SUMMARY cards and one startup.',
             'status': 'Source-feasible; returned diagnostic input/capacity evidence only. Resource savings, latency and energy are unmeasured.',
             'prohibition': 'Updated ACTING weights/LoRA cannot serve permanently frozen BASE SUMMARY under this immutable-BASE contract.'},
            {'candidate': 'Increase batching of independent pending original attempts',
             'mechanism': 'max-num-seqs1 and sequential pending attempts leave no independent work for service batching.',
             'status': 'Deferred: requires a separate scheduling/capture/session contract, original distinct seeds/order/objective, full1800s lifetimes and Docker/CPU/RAM ownership. Raising max-num-seqs alone creates no work and cannot bypass original queue caps.'},
            {'candidate': 'Optimize SUMMARY prefill/decode after measuring its critical path',
             'mechanism': 'Only synchronous SUMMARY time can block the next actor call; PP3/one-sequence communication may matter when SUMMARY runs.',
             'status': 'Hypothesis only; whole-cycle retained actor/SUMMARY/tool/setup/validation/drain timing required before selecting launch or kernel tuning.'}],
        existing_shared_first_decision={'failure_audit': packet.link(failure_path),
            'queue_receipt': packet.link(shared_job / 'receipt.json'), 'exit_code': 1,
            'returned_request_metadata': failure['actual_phase_values'],
            'first_local_failure': failure['first_local_failure'],
            'exact_root_cleanup': packet.link(reconciliation_path), 'exact_root_cleanup_success': True,
            'original_phase_C1_promoted': False,
            'held_system_interpreter_overlay': packet.link(paths[7]),
            'new_fresh_v2_template_prepared': (packet.HERE / (shared_prefix + '-held-service-template-v2.json')).exists()},
        missing_evidence=[
            'No strict actual shared diagnostic C0. The system-Python3.12.3 v2 wrapper guards both pidfd APIs before launch; original cleanup and lifetimes remain intact.',
            'PP3-to-PP1 SUMMARY numerical qualification: matched represented input/tokenization/sampling, native pre/postprocessing finite distributions and selected-logprob errors against appropriate retained/high-precision references, with justified tolerances declared first. Generated-token equality and finite HTTP scores are insufficient.',
            'Role/session isolation: frozen BASE alias/checkpoint/source and loaded_lora_adapter_ids=[] throughout; ACTING and SUMMARY classifications, original thinking/sampling/q bodies and distinct logical request histories preserved on one verified physical owner.',
            'ACTING native CURRENT coverage and original .02mean/.10max selected-action density gates. Independent full-policy forward and SUMMARY density remain unqualified.',
            'New explicit shared-owner validator/collector/lifecycle scope, actual launch/lease/owner/cgroup/resident identity and one cleanup; all old distinct-owner paths remain unchanged.',
            'Original complete GRPO cycle, genuine learner update/gradients and equivalent-quality timing/energy. Partial BASE rollouts and first-decision requests establish none of these.'],
        bounded_next_steps=[
            'After actual epoch2 closes, root admits the unchanged strict v5 audit/CURRENT readouts from the new guide, preserving earned seeds and no episode replay.',
            'On CPU, inspect retained immutable shared-v1 request/capacity/native witnesses under a separately admitted readout budget. Reuse actual returned requests and retained operation references where represented inputs/source math match; retain C1 and successful root cleanup as separate evidence.',
            'If retained native tensors support the required PP3/PP1 comparison, run only the bounded CPU readout. If unavailable or first-decision C0 is required, root chooses a fresh bounded GPU5 v2 diagnostic using actual fresh service.build, system-Python pidfd proof, fixed original SUMMARY operand and original9CPU68GiB/30000MiB envelope; no completed episode replay.',
            'Only after role/capacity/numerical/lifecycle admission, prepare a separate immutable-BASE shared candidate for the next original pending episode; compare entire-cycle time/energy at equivalent quality. Do not raise original caps or reinterpret frozen checkpoints.'],
        admissions={'numerical': False, 'role_reuse': False, 'optimizer': False, 'K6': False,
            'full_cycle': False, 'quality': False, 'performance': False},
        CPU={'affinity': [45], 'math_threads': 1, 'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'wall_seconds': time.monotonic()-began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'read_bytes': packet.READ_BYTES, 'max_read_bytes': 8*2**20},
        GPU_HTTP_framework_container_service_signal_calls=0, mutable_sampler_or_episode_arrays_read_or_hashed=False,
        dense_model_or_large_source_hashes=False)
    result = packet.write(packet.output('role-wait-shared-BASE-source-audit-v1.json'), value)
    print(json.dumps({'audit': result, 'CPU': value['CPU'], 'physical_roles': {k:v['GPUs'] for k,v in roles.items()}}))


if __name__ == '__main__':
    main()

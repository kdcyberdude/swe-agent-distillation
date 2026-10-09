"""Small closed-metadata/actual-builder preparation of a held fresh native pair."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_action_journal_service_resume_20261009 as actor
import grpo31_ACTING_action_journal_controller_resume_20261009 as controller

HERE, ROOT = Path(__file__).resolve().parent, actor.d.ROOT
PREFIX = 'grpo31-ACTING-action-journal-'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    if Path(path).stat().st_size > 2*2**20: raise ValueError('Bounded2MiB metadata')
    return json.loads(Path(path).read_text())


def append(name, value):
    path = HERE/(PREFIX+name)
    with path.open('x') as stream: json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    return path


def main():
    if os.sched_getaffinity(0) != {45}: raise ValueError('Bounded CPU45 source prep')
    began = time.monotonic()
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_ACTING_observer_profile_CPU_journal_screen_resume_20261009_v1'
    gate_paths = [queue/name for name in ('job.json', 'launch.json', 'receipt.json')]
    gate_paths.append(HERE/'grpo31-ACTING-observer-profile-CPU-journal-screen-result-v1.json')
    job, launch, receipt, result = (read(path) for path in gate_paths)
    if receipt['exit_code'] != 0 or receipt['timed_out'] or receipt.get('resource_violation') is not None:
        raise ValueError('Actual journal retained CPU C0 first')
    if result['status'] != 'ACTION_JOURNAL_RETAINED_BYTE_SEMANTIC_CRASH_PREFIX_SCREENED' or not result['semantic_crash_prefix']['exact_original_bytes_and_token_CURRENT_read_after_write_join']:
        raise ValueError('Actual retained numerical/record joins and crash prefixes first')
    gain = result['operation_screen']['journal_speedup_descriptive_only']
    if not gain > 1.1: raise ValueError('CPU filesystem screen must show a promising provisional leaf gain')
    if launch['job_sha256'] != sha(gate_paths[0]) or launch['source_sha256'] != job['source_sha256']:
        raise ValueError('Exact completed CPU source closure')
    gate = {str(path): sha(path) for path in gate_paths}
    added = [Path(__file__).resolve(), Path(actor.__file__).resolve(), Path(controller.__file__).resolve(),
        HERE/'grpo31_ACTING_action_journal_core_resume_20261009.py',
        HERE/'grpo31_ACTING_action_journal_writer_resume_20261009.py',
        HERE/'grpo31-ACTING-action-journal-site-v1/sitecustomize.py',
        HERE/'grpo31_ACTING_observer_profile_action_journal_resume_20261009.py']
    for path in added: compile(ast.parse(path.read_text()), str(path), 'exec')
    operand = HERE/'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json'
    fixture = read(operand)
    runtime = append('runtime-preparation-v1.json', dict(schema='ACTING_action_journal_runtime_preparation_v1',
        default_off=True, CPU_screen_C0={'label':job['label'], 'source_evidence':gate},
        provisional_writer_leaf_speedup=gain, controlled_IO_or_native_performance_qualified=False,
        request_body_sha256=fixture['request_body_sha256'], request_prompt_tokens=2626,
        source_sha256={**gate, **{str(path):sha(path) for path in added}},
        original_selected_CURRENT_thresholds={'mean_abs':.02,'max_abs':.10},
        durability_contract_change='Complete contemporaneous action records durably committed before worker callback return; intermediate individual file fsync order is changed.',
        original_math_sampling_q_seed_thinking_and_maxoutput_unchanged=True))
    old = HERE/'grpo31-ACTING-observer-profile-source-packet-v2.json'; packet = read(old)
    supplement = read(HERE/'grpo31-ACTING-observer-profile-controller-source-supplement-v2.json')
    sources = dict(packet['source_sha256'])
    sources.update({str(Path(name).relative_to(ROOT)):digest for name,digest in supplement['source_sha256'].items()})
    sources.update({str(path.relative_to(ROOT)):sha(path) for path in [*added, runtime, operand, *gate_paths]})
    packet.update(source_sha256=sources, default_off=True,
        scope=packet['scope']+' Fresh matched original fixed ACTING control and explicit complete-action durability candidate; no episode replay or whole-policy/quality authority.')
    source_packet = append('source-packet-v1.json', packet)
    templates = {}; builds = {}; header_bytes = 0
    for mode, identity in actor.IDENTITIES.items():
        if (actor.d.LAB/'experiments'/identity).exists() or actor.private_tmp(identity).exists():
            raise ValueError('Fresh intended artifact/privateTMP absent first')
        value = actor.build('actor', identity, actor.PORTS[mode], False)
        again = actor.build('actor', identity, actor.PORTS[mode], False)
        if value != again: raise ValueError('Actual intended service builder mismatch')
        header_bytes += 2*value['model_witness']['header_bytes_read']
        templates[mode] = append(mode+'-held-service-template-v2.json', value)
        ns, actual = controller.prepared(mode)
        if ns['cleanup'].__code__ != controller.original.cleanup.__code__ or ns['service_argv'].__code__ != controller.original.service_argv.__code__:
            raise ValueError('Original cleanup/dynamic CPU functions changed')
        builds[mode] = dict(identity=identity, port=actor.PORTS[mode], template_sha256=sha(templates[mode]),
            actual_builder_equal=True, artifact_and_private_TMP_absent=True, model_payload_bytes_read=0,
            worker_request_and_exact_owner_cleanup_unchanged=True)
    pins = {str(ROOT/name):digest for name,digest in actor.source_pins().items()}
    pins.update({str(path):sha(path) for path in templates.values()})
    packets = {}
    for mode in actor.IDENTITIES:
        prep = dict(schema='ACTING_action_journal_fresh_matched_GPU_preparation_v1', default_off=True,
            dispatch_admitted=False, mode=mode, source_sha256=pins, CPU_screen_C0=runtime.as_posix(),
            command=['/usr/bin/python3', str(Path(controller.__file__).resolve()), '--run', '--plan',
                str(HERE/(PREFIX+mode+'-admitted-plan-v2.json')), '--output','{output}'],
            decision='Measure one unchanged original fixed ACTING call with original durability control versus explicitly qualified complete-action journal; all native/token/CURRENT/cleanup checks still required.',
            held_service_template={'path':str(templates[mode]),'sha256':sha(templates[mode])},
            exact_original_operand={'path':str(operand),'sha256':sha(operand)},
            budget=dict(GPUs=[5], queue_CPU=9, service_CPU=8, controller_CPU=1, host_RAM_GiB=68,
                per_GPU_memory_MiB=30000, setup_seconds=220, HTTP_seconds=120, HTTP_child_wall_seconds=125,
                cleanup_seconds=45, service_hard_seconds=600, service_stop_seconds=20, controller_seconds=630, queue_seconds=650),
            aggregate_cost=dict(fresh_pair_jobs=2, normal_budget_seconds=780, sum_queue_reservations_seconds=1300,
                serialized_control_then_candidate=True, not_automatic_dispatch=True),
            original_episode_deadline_seconds=1800, original_max_steps=60, episode_replay=False,
            q_sampling_thinking_seed_and_maxoutput_unchanged=True, selected_CURRENT_parity_mean_max=[.02,.10],
            changed_intermediate_durability_contract=mode=='journal', journal_quota_bytes=8*2**20,
            actual_native_fsync_order_and_full_witness_gate_not_yet_earned=True,
            whole_cycle_or_quality_or_hardware_limit_or_optimizer_K6_authority=False,
            root_latebinding='Exact held sources + held GPUprep + new root review; flip default_off/dispatch_admitted only. MF adds actualAP and root_authorized_once True. Candidate waits for fresh control C0 plus strict CPU checks.')
        p = append(mode+'-GPU-preparation-v2.json',prep)
        mf = dict(kind='diagnostic', label='grpo31_ACTING_action_journal_'+mode+'_resume_20261009_v1',
            default_off=True, dispatch_allowed=False, root_authorized_once=False, gpus=[5], cpu_threads=9,
            worker_threads=1, max_ram_gib=68, max_gpu_memory_mib={'5':30000}, timeout_seconds=650,
            diagnostic_timing=True, environment={}, command=prep['command'], decision=prep['decision'],
            source_sha256={**pins,str(p):sha(p)})
        m = append(mode+'manifest-preparation-v1.json',mf)
        packets[mode] = dict(preparation_path=str(p), preparation_sha256=sha(p), manifest_path=str(m), manifest_sha256=sha(m))
    proof = append('actual-builder-source-proof-v1.json', dict(schema='ACTING_action_journal_actual_fresh_source_builder_proof_v1',
        packets=packets, builders=builds, CPU_gate_C0_bound=gate, leaf_gain_provisional=gain,
        all_original_service_worker_request_cleanup_bytecode_reused=True,
        math_and_terminal_source_bodies_unmodified=True, actual_executed_native_fsync_ack_unearned=True,
        fresh_control_then_strict_CPU_then_candidate_contract=True, no_GPU_HTTP_framework_or_model_payload_calls=True,
        CPU=dict(affinity=[45], seconds=time.monotonic()-began, header_bytes_read=header_bytes,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(packets=packets, source_proof_sha256=sha(proof), held_source_count=len(pins),
        runtime_preparation_sha256=sha(runtime), source_packet_sha256=sha(source_packet))))


if __name__ == '__main__': main()

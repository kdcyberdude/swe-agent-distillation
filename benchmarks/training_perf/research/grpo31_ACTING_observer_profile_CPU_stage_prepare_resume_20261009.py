"""Source-only preparation; bind retained timing only after strict CPU C0."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_observer_profile_CPU_stage_analysis_resume_20261009 as reader

HERE, ROOT, PREFIX = reader.HERE, reader.ROOT, reader.PREFIX
PROSPECTIVE = HERE/(PREFIX+'prospective-preparation-v1.json')
def append(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')


def manifest(plan, path):
    return dict(kind='cpu', label=plan['CPU_job_label'], default_off=True, dispatch_allowed=False,
        root_authorized_once=False, gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=2,
        timeout_seconds=120, command=plan['command'], environment={}, decision=plan['decision'],
        source_sha256={**plan['source_sha256'], str(path): reader.sha(path)})


def source_prep():
    began = time.monotonic()
    paths = [Path(__file__).resolve(), Path(reader.__file__).resolve(), Path(reader.original.__file__).resolve(),
        HERE/'grpo31_ACTING_observer_profile_resume_20261009.py',
        HERE/'grpo31_ACTING_observer_profile_CPU_readout_v2_resume_20261009.py',
        ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py']
    sources = {str(path): reader.sha(path) for path in paths}
    for path in paths: compile(path.read_text(), str(path), 'exec')
    plan = dict(schema='ACTING_qualified_wall_stage_analysis_prospective_v1',
        default_off=True, dispatch_admitted=False, source_sha256=sources,
        CPU_job_label='grpo31_ACTING_observer_profile_CPU_wall_stage_analysis_resume_20261009_v1',
        command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--plan', str(reader.ACTUAL), '--output', str(reader.OUTPUT)],
        decision='Rank descriptive original ACTING costs after exact selected CURRENT/native/cleanup CPU C0; choose the next bounded source-preserving probe.',
        wall_CPU=None, control_CPU=None, evidence_binding_required_after_strict_CPU_C0=True,
        resource_bounds=dict(CPU=1, math_threads=1, RAM_GiB=2, worker_seconds=110, queue_seconds=120),
        selected_CURRENT_thresholds={'mean_abs': .02, 'max_abs': .10},
        original_seeds_limits_sampling_and_current_contract_unchanged=True,
        no_new_policy_quality_hardware_limit_or_optimizer_authority=True)
    append(PROSPECTIVE, plan)
    names = {reader.COPY: 30, reader.HEAD: 10, reader.HASH: 8, reader.FILE_HASH: 4,
        reader.RAW: 2, reader.COMMIT: 2, reader.WORKER: 2, reader.SAMPLER: 20, reader.OBSERVE: 80}
    doubled = {reader.COPY, reader.HASH, reader.FILE_HASH}
    stages = {name: dict(count=2 if name in doubled else 1, sum_ns=total*10**6,
        min_ns=total*10**6//(2 if name in doubled else 1),
        max_ns=total*10**6//(2 if name in doubled else 1), exceptions=0) for name, total in names.items()}
    timed = dict(mode='wall', GPU_synchronizations_added=0, native_CURRENT_function_bytecode_unchanged=True,
        nested_stage_times_not_additive=True, copy_wall_includes_prior_GPU_readiness=True, stages=stages)
    check = reader.analyze_timing(timed, 1, .1)
    if check['observe_unattributed_seconds_interval'] != [.006, .01] or check['one_identical_full_row_SHA_reuse_max_saving_seconds'] != .004:
        raise ValueError('Nested timing decomposition or identical-hash upper bound changed')
    timed_bad = copy.deepcopy(timed); timed_bad['stages'][reader.HASH]['count'] = 1
    try: reader.analyze_timing(timed_bad, 1, .1)
    except ValueError: pass
    else: raise ValueError('Missing original hash witness accepted')
    proof = HERE/(PREFIX+'source-proof-v1.json')
    append(proof, dict(schema='ACTING_descriptive_nested_timing_source_proof_v1',
        prospective_preparation={'path': str(PROSPECTIVE), 'sha256': reader.sha(PROSPECTIVE)},
        source_sha256=sources, nested_observer_total_not_added_to_components=True,
        mixed_manifest_and_receipt_SHA_only_subtracted_as_interval=True,
        original_stage_counts_required=True, invalid_stage_count_rejected=True,
        original_admission_main_function_bytecode_reused=True,
        synthetic_stage_analysis=check, actual_timing_numerical_or_model_payload_reads=0,
        GPU_HTTP_service_framework_calls=0,
        CPU=dict(affinity=sorted(os.sched_getaffinity(0)), seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(prospective_sha256=reader.sha(PROSPECTIVE), source_proof_sha256=reader.sha(proof))))


def bind():
    plan = reader.read(PROSPECTIVE); prepared = copy.deepcopy(plan); total = 0
    sources = dict(plan['source_sha256'], **{str(PROSPECTIVE): reader.sha(PROSPECTIVE)})
    for mode, role in [('wall', 'wall_CPU'), ('original_control', 'control_CPU')]:
        queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/('grpo31_ACTING_observer_profile_CPU_'+mode+'_resume_20261009_v2')
        paths = {key: queue/name for key, name in [('job', 'job.json'), ('launch', 'launch.json'), ('receipt', 'receipt.json')]}
        paths['result'] = HERE/('grpo31-ACTING-observer-profile-CPU-'+mode+'-result-v2.json')
        paths['plan'] = HERE/('grpo31-ACTING-observer-profile-CPU-'+mode+'-admitted-plan-v2.json')
        total += sum(path.stat().st_size for path in paths.values())
        reader.require(total <= 8*2**20, 'Bounded actual strict CPU metadata/result binding')
        evidence = {key: {'path': str(path), 'sha256': reader.sha(path)} for key, path in paths.items()}
        result, actual = reader.closed_cpu(evidence)
        reader.require(result['mode'] == mode, 'Exact closed original strict CPU mode')
        prepared[role] = evidence
        sources.update(actual['source_sha256']); sources.update({str(path): reader.sha(path) for path in paths.values()})
    prepared.update(schema='ACTING_qualified_wall_stage_analysis_ready_v1', source_sha256=sources,
        evidence_binding_required_after_strict_CPU_C0=False)
    append(reader.PREP, prepared)
    held = HERE/(PREFIX+'ready-manifest-v1.json'); append(held, manifest(prepared, reader.PREP))
    print(json.dumps(dict(ready_preparation_sha256=reader.sha(reader.PREP), ready_manifest_sha256=reader.sha(held),
        held_sources=len(sources), actual_AP_sources=len(sources)+2, actual_MF_sources=len(sources)+3,
        closed_CPU_metadata_bytes=total, actual_artifact_timing_or_transport_reads=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-prep', action='store_true'); parser.add_argument('--bind-strict-CPU-C0', action='store_true')
    args = parser.parse_args()
    if not args.source_prep and not args.bind_strict_CPU_C0: print('DEFAULT_OFF'); return
    if os.sched_getaffinity(0) != {45}: raise ValueError('CPU45 bounded source/metadata preparation')
    if args.source_prep: source_prep()
    else: bind()


if __name__ == '__main__':
    main()

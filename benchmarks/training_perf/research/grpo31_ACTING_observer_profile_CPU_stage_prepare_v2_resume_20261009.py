"""Append-only parent-scope correction; preserve the first analysis C1."""
import copy
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_observer_profile_CPU_stage_analysis_v2_resume_20261009 as reader
import grpo31_ACTING_observer_profile_CPU_stage_prepare_resume_20261009 as old


def main():
    if os.sched_getaffinity(0) != {45}: raise ValueError('Bounded CPU45 source/metadata correction')
    began = time.monotonic(); prior = reader.prior; sha = prior.sha
    held = prior.read(prior.PREP); result = copy.deepcopy(held)
    queue = prior.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/held['CPU_job_label']
    paths = [queue/name for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    paths.extend([prior.ACTUAL, Path(reader.__file__).resolve(), Path(__file__).resolve(),
        prior.HERE/'grpo31-ACTING-observer-profile-wall-held-service-template-v2.json'])
    if prior.read(queue/'receipt.json')['exit_code'] != 1: raise ValueError('Retain actual analysis v1 C1')
    for role in ('wall_CPU', 'control_CPU'): prior.closed_cpu(result[role])
    timed = dict(mode='wall', GPU_synchronizations_added=0, native_CURRENT_function_bytecode_unchanged=True,
        nested_stage_times_not_additive=True, copy_wall_includes_prior_GPU_readiness=True, stages={})
    doubled = {prior.COPY, prior.HASH, prior.FILE_HASH}
    for name in (prior.COPY, prior.HEAD, prior.HASH, prior.FILE_HASH, prior.RAW, prior.COMMIT, prior.WORKER, prior.SAMPLER, prior.OBSERVE):
        count = 448 if name in doubled else 226 if name in (prior.SAMPLER, prior.OBSERVE) else 224
        timed['stages'][name] = dict(count=count, sum_ns=count*1000, min_ns=1000, max_ns=1000, exceptions=0)
    check = reader.analyze_timing(timed, 224, 1.0)
    if any(row['count'] != 226 or row['extra_call_count_diagnostic'] != 2 for row in check['unassigned_parent_call_totals'].values()):
        raise ValueError('Mixed-scope parent counts were rewritten or omitted')
    bad = copy.deepcopy(timed); bad['stages'][prior.COPY].update(count=447, sum_ns=447000)
    try: reader.analyze_timing(bad, 224, 1.0)
    except ValueError: pass
    else: raise ValueError('Missing exact leaf coverage accepted')
    proof = prior.HERE/(prior.PREFIX+'scope-correction-source-proof-v2.json')
    old.append(proof, dict(schema='ACTING_leaf_scope_parent_count_correction_source_proof_v2',
        retained_first_failure='Analysis v1 exact finite stage counts original_native_sampler_total; C1 retained',
        failed_evidence_sha256={str(path): sha(path) for path in paths[:5]},
        actual_timing_payload_recalculation_or_reads=0,
        exact_leaf_coverage_preserved=True, synthetic226parent224action_regression_passed=True,
        missing_leaf_rejected=True, unmatched_parent_totals_retained_without_scope_attribution=True,
        original_native_q_tokens_CURRENT_and_CPU_C0_guards_unchanged=True,
        original_CPU_admission_main_bytecode_reused=True, source_only_proof=check,
        CPU=dict(affinity=[45], seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    result['schema'] = 'ACTING_qualified_wall_action_leaf_analysis_ready_v2'
    result['CPU_job_label'] = 'grpo31_ACTING_observer_profile_CPU_wall_stage_analysis_resume_20261009_v2'
    result['command'] = ['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--plan', str(reader.ACTUAL), '--output', str(reader.OUTPUT)]
    result['source_sha256'].update({str(path): sha(path) for path in [*paths, prior.PREP, proof]})
    result['first_analysis_C1_retained'] = True
    old.append(reader.PREP, result)
    mf = prior.HERE/(prior.PREFIX+'ready-manifest-v2.json'); old.append(mf, old.manifest(result, reader.PREP))
    print(json.dumps(dict(ready_preparation_sha256=sha(reader.PREP), ready_manifest_sha256=sha(mf),
        source_proof_sha256=sha(proof), held_sources=len(result['source_sha256']),
        actual_AP_sources=len(result['source_sha256'])+2, actual_MF_sources=len(result['source_sha256'])+3)))


if __name__ == '__main__': main()

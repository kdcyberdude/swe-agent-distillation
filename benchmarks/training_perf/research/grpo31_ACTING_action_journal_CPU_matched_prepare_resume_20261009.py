"""Source prep now; closed strict CPU C0 metadata binding later."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_action_journal_CPU_matched_analysis_resume_20261009 as reader
import grpo31_ACTING_observer_profile_CPU_stage_prepare_resume_20261009 as shared

PROSPECTIVE=reader.HERE/(reader.PREFIX+'prospective-preparation-v1.json')


def source_prep():
    began=time.monotonic()
    paths=[Path(__file__).resolve(),Path(reader.__file__).resolve(),Path(reader.original.__file__).resolve(),
        Path(reader.qualified.__file__).resolve()]
    sources={str(path):reader.sha(path) for path in paths}
    check=reader.scalar_comparison(4.,2.,224)
    if check['speedup_descriptive_only']!=2 or check['HTTP_seconds_saved']!=2:raise ValueError('Scalar comparison changed')
    for value in (0.,float('nan'),float('inf')):
        try:reader.scalar_comparison(value,2.,224)
        except ValueError:pass
        else:raise ValueError('Invalid actual duration accepted')
    plan=dict(schema='ACTING_journal_matched_scalar_CPU_prospective_v1',default_off=True,dispatch_admitted=False,
        CPU_job_label='grpo31_ACTING_action_journal_CPU_matched_analysis_resume_20261009_v1',source_sha256=sources,
        command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--plan',str(reader.ACTUAL),'--output',str(reader.OUTPUT)],
        control_CPU=None,journal_CPU=None,evidence_binding_required_after_both_strict_CPU_C0=True,
        decision='Compare source-qualified exact original fixed ACTING call scalars; retain uncontrolled shared-host/IO uncertainty and changed complete-action durability.',
        resource_bounds=dict(CPU=1,math_threads=1,RAM_GiB=2,worker_seconds=110,queue_seconds=120),
        numerical_witness_recalculation_or_model_GPU_calls=False,fullpolicy_quality_optimizer_K6_hardware_limit_authority=False)
    shared.append(PROSPECTIVE,plan)
    proof=reader.HERE/(reader.PREFIX+'source-proof-v1.json')
    shared.append(proof,dict(schema='ACTING_journal_matched_scalar_source_proof_v1',exact_synthetic_ratio=True,
        nonfinite_nonpositive_duration_rejected=True,original_CPU_admission_main_reused=True,
        actual_GPU_or_strict_results_or_witness_payload_reads=0,
        CPU=dict(affinity=[45],seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(prospective_sha256=reader.sha(PROSPECTIVE),source_proof_sha256=reader.sha(proof))))


def bind():
    plan=reader.read(PROSPECTIVE);ready=copy.deepcopy(plan)
    sources=dict(plan['source_sha256'],**{str(PROSPECTIVE):reader.sha(PROSPECTIVE)})
    total=0
    for mode in ('control','journal'):
        queue=reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/('grpo31_ACTING_action_journal_CPU_'+mode+'_resume_20261009_v1')
        paths={key:queue/name for key,name in [('job','job.json'),('launch','launch.json'),('receipt','receipt.json')]}
        paths['result']=reader.HERE/('grpo31-ACTING-action-journal-CPU-'+mode+'-result-v1.json')
        paths['plan']=reader.HERE/('grpo31-ACTING-action-journal-CPU-'+mode+'-admitted-plan-v1.json')
        total+=sum(path.stat().st_size for path in paths.values());reader.require(total<=8*2**20,'Bounded closed strict CPU metadata')
        evidence={key:{'path':str(path),'sha256':reader.sha(path)} for key,path in paths.items()}
        result,actual=reader.qualified.closed_cpu(evidence);reader.require(result['mode']==mode,'Exact strict CPU mode')
        ready[mode+'_CPU']=evidence;sources.update(actual['source_sha256']);sources.update({str(path):reader.sha(path) for path in paths.values()})
    ready.update(schema='ACTING_journal_matched_scalar_CPU_ready_v1',source_sha256=sources,evidence_binding_required_after_both_strict_CPU_C0=False)
    shared.append(reader.PREP,ready)
    mf=reader.HERE/(reader.PREFIX+'ready-manifest-v1.json');shared.append(mf,shared.manifest(ready,reader.PREP))
    print(json.dumps(dict(ready_preparation_sha256=reader.sha(reader.PREP),ready_manifest_sha256=reader.sha(mf),held_sources=len(sources),actual_AP_sources=len(sources)+2,actual_MF_sources=len(sources)+3,closed_metadata_bytes=total,artifact_transport_or_witness_reads=0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-prep',action='store_true');parser.add_argument('--bind-strict-CPU-C0',action='store_true')
    args=parser.parse_args()
    if not args.source_prep and not args.bind_strict_CPU_C0:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded CPU45 source/closed metadata only')
    if args.source_prep:source_prep()
    else:bind()


if __name__=='__main__':main()

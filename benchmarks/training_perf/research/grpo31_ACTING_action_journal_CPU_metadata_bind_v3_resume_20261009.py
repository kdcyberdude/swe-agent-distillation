"""Held retry CPU source packet; metadata-only binding after genuine GPU C0."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import time
from types import FunctionType

import grpo31_ACTING_action_journal_CPU_readout_v2_resume_20261009 as reader
import grpo31_ACTING_observer_profile_CPU_prepare_resume_20261009 as old

HERE, ROOT, PREFIX=reader.HERE,reader.ROOT,reader.PREFIX


def prospective(mode):return HERE/(PREFIX+'CPU-'+mode+'-prospective-preparation-v1.json')


def source_prep():
    began=time.monotonic()
    gpu=old.read(HERE/'grpo31-ACTING-action-journal-journal-GPU-preparation-v3.json')
    sources=dict(gpu['source_sha256'])
    supplement=HERE/'grpo31-ACTING-action-journal-CPU-reader-source-supplement-v1.json'
    sources.update(old.read(supplement)['source_sha256']);sources[str(supplement)]=old.sha(supplement)
    for path in [Path(__file__).resolve(),Path(reader.__file__).resolve(),Path(reader.old.__file__).resolve(),
        Path(old.__file__).resolve()]:
        sources[str(path)]=old.sha(path)
    reader.old.retained_assess()
    original=old.read(HERE/'grpo31-ACTING-action-journal-CPU-journal-prospective-preparation-v1.json')
    _,actual,output=reader.route('journal')
    plan=copy.deepcopy(original)
    plan.update(schema='ACTING_action_journal_retry_original_strict_CPU_prospective_v1',source_sha256=sources,
        CPU_job_label='grpo31_ACTING_action_journal_CPU_journal_resume_20261009_v2',
        command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--plan',str(actual),'--output',str(output)],
        held_service_template=gpu['held_service_template'],original_GPU_job_label='grpo31_ACTING_action_journal_journal_resume_20261009_v2',
        actual_GPU_plan=str(HERE/'grpo31-ACTING-action-journal-journal-admitted-plan-v3.json'),
        journal_writer_source={'path':str(HERE/'grpo31_ACTING_action_journal_writer_v3_resume_20261009.py'),
            'sha256':old.sha(HERE/'grpo31_ACTING_action_journal_writer_v3_resume_20261009.py')},
        runtime_preparation={'path':str(HERE/'grpo31-ACTING-action-journal-runtime-preparation-v3.json'),
            'sha256':old.sha(HERE/'grpo31-ACTING-action-journal-runtime-preparation-v3.json')})
    pp=prospective('journal');old.write(pp,plan)
    proof=HERE/(PREFIX+'CPU-source-inverse-proof-v1.json')
    old.write(proof,dict(schema='ACTING_retry_CPU_source_inverse_v1',original_full_strict_assess_function_reused=True,
        original_native_CURRENT_density_token_owner_cleanup_unchanged=True,
        original_complete_action_executed_fsync_acknowledgement_and_materialized_byte_checks_reused=True,
        numerical_payload_or_model_framework_GPU_calls=0,
        prospective={'path':str(pp),'sha256':old.sha(pp)},held_sources=len(sources),
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(prospective_preparation_sha256=old.sha(pp),source_proof_sha256=old.sha(proof))))


def bind(mode):
    namespace=dict(old.__dict__,HERE=HERE,ROOT=ROOT,PREFIX=PREFIX,prospective=prospective,reader=reader)
    function=old.bind_metadata
    FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-prep',action='store_true')
    parser.add_argument('--bind-metadata',choices=reader.MODES);args=parser.parse_args()
    if not args.source_prep and not args.bind_metadata:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('CPU45 bounded source/metadata only')
    if args.source_prep:source_prep()
    else:bind(args.bind_metadata)


if __name__=='__main__':main()

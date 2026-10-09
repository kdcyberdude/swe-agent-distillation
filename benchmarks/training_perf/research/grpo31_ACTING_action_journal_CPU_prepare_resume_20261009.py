"""Held exact native/journal reader preparation and metadata-only post-C0 binder."""
import argparse
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

import grpo31_ACTING_action_journal_CPU_readout_resume_20261009 as reader
import grpo31_ACTING_observer_profile_CPU_prepare_resume_20261009 as old

HERE,ROOT,PREFIX=reader.HERE,reader.ROOT,reader.PREFIX


def prospective(mode):return HERE/(PREFIX+'CPU-'+mode+'-prospective-preparation-v1.json')


def source_prep():
    sources={str(Path(reader.__file__).resolve()):old.sha(reader.__file__),
        str(Path(__file__).resolve()):old.sha(__file__)}
    proof=HERE/'grpo31-ACTING-action-journal-writer-source-proof-and-supplement-v1.json'
    supplement=old.read(proof)
    sources.update(supplement['source_sha256']);sources[str(proof)]=old.sha(proof)
    reader.retained_assess()  # Exact inverse proof for the original body.
    packets={}
    for mode in reader.MODES:
        gpu=old.read(HERE/(PREFIX+mode+'-GPU-preparation-v2.json'))
        _,actual,output=reader.route(mode)
        prep=dict(schema='ACTING_action_journal_original_strict_CPU_prospective_v1',default_off=True,
            dispatch_admitted=False,mode=mode,source_sha256={**gpu['source_sha256'],**sources},
            CPU_job_label='grpo31_ACTING_action_journal_CPU_'+mode+'_resume_20261009_v1',
            command=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--plan',str(actual),'--output',str(output)],
            decision='Earn exact original fixed ACTING native/token/CURRENT/owner/cleanup checks; candidate additionally earns actual executed-invocation journal acknowledgements and byte-identical materializations.',
            evidence=None,artifact=None,held_service_template=gpu['held_service_template'],fixed_original_operand=gpu['exact_original_operand'],
            original_GPU_job_label='grpo31_ACTING_action_journal_'+mode+'_resume_20261009_v1',
            actual_GPU_plan=str(HERE/(PREFIX+mode+'-admitted-plan-v2.json')),
            evidence_binding_required_after_GPU_C0=True,selected_CURRENT_thresholds={'mean_abs':.02,'max_abs':.10},
            journal_writer_source={'path':str(HERE/'grpo31_ACTING_action_journal_writer_v2_resume_20261009.py'),
                'sha256':old.sha(HERE/'grpo31_ACTING_action_journal_writer_v2_resume_20261009.py')},
            runtime_preparation={'path':str(HERE/(PREFIX+'runtime-preparation-v2.json')),
                'sha256':old.sha(HERE/(PREFIX+'runtime-preparation-v2.json'))},
            resource_bounds=dict(CPU=1,math_threads=1,RAM_GiB=2,worker_seconds=110,queue_seconds=120,journal_bytes=8*2**20),
            no_full_policy_quality_optimizer_K6_or_hardware_limit_authority=True)
        path=prospective(mode);old.write(path,prep)
        packets[mode]={'path':str(path),'sha256':old.sha(path),'sources':len(prep['source_sha256'])}
    proof_path=HERE/(PREFIX+'CPU-source-inverse-proof-v1.json')
    old.write(proof_path,dict(schema='ACTING_action_journal_CPU_original_math_reader_source_inverse_v1',
        original_reader_sha256=old.sha(reader.base.__file__),original_receipt_reader_v2_sha256=old.sha(reader.old.__file__),
        new_reader_sha256=old.sha(reader.__file__),original_full_assess_body_inverse_exact_except_profile_timing_expectation=True,
        original_chat_terminal_native_token_selected_score_current_density_resident_cleanup_guards_unchanged=True,
        candidate_journal_source_invocation_ack_and_all_original_record_bytes_required=True,
        numerical_payload_or_GPU_reads=0,packets=packets))
    print(json.dumps(dict(packets=packets,source_inverse_proof_sha256=old.sha(proof_path))))


def bind(mode):
    namespace=dict(old.__dict__,HERE=HERE,ROOT=ROOT,PREFIX=PREFIX,prospective=prospective,
        reader=SimpleNamespace(**reader.__dict__))
    function=old.bind_metadata
    FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-prep',action='store_true')
    parser.add_argument('--bind-metadata',choices=reader.MODES);args=parser.parse_args()
    if not args.source_prep and not args.bind_metadata:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded source-only CPU45')
    if args.source_prep:source_prep()
    else:bind(args.bind_metadata)


if __name__=='__main__':main()

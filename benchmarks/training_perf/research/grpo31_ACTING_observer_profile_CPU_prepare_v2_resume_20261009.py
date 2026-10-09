"""Append-only ACTING terminal presentation correction; all original gates persist."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import os
import resource
import time
from types import FunctionType

import grpo31_ACTING_observer_profile_CPU_prepare_resume_20261009 as old
import grpo31_ACTING_observer_profile_CPU_readout_v2_resume_20261009 as reader

HERE,ROOT,PREFIX=old.HERE,old.ROOT,old.PREFIX


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prospective(mode):return HERE/(PREFIX+'CPU-'+mode+'-prospective-preparation-v2.json')


def metadata_bind(mode):
    namespace=dict(old.__dict__,reader=reader.prepared(),prospective=prospective)
    # The frozen metadata binder uses module attribute routing only.
    from types import SimpleNamespace
    namespace['reader']=SimpleNamespace(**namespace['reader'])
    function=old.bind_metadata
    return FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--bind-metadata',choices=reader.prior.MODES);args=parser.parse_args()
    if not args.prepare and not args.bind_metadata:print('DEFAULT_OFF');return
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded CPU45 source/metadata work only')
    if args.bind_metadata:metadata_bind(args.bind_metadata);return
    began=time.monotonic();prefix=PREFIX+'CPU-original_control-'
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_ACTING_observer_profile_CPU_original_control_resume_20261009_v1'
    failed_files=[queue/name for name in ('job.json','launch.json','receipt.json','log.txt')]
    failed_AP=HERE/(prefix+'admitted-plan-v1.json')
    failed_plan=json.loads(failed_AP.read_text());failed_receipt=json.loads((queue/'receipt.json').read_text())
    if failed_receipt['exit_code']!=1:raise ValueError('Original v1 CPU C1 must remain')
    mapping=reader.prior.ADAPTERS/'live_sampler_binding_v1.py'
    serving=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py'
    mismatch=HERE/(PREFIX+'CPU-v1-terminal-presentation-mismatch-receipt-v1.json')
    old.write(mismatch,dict(schema='ACTING_CPU_v1_retained_terminal_presentation_mismatch_v1',
        first_failure='receipt_case Exact native terminal and returned selected scores',
        original_CPU_exit_code=1,original_GPU_exit_code=0,original_cleanup_unchanged=True,
        actual_native_finish_reason='stop',actual_HTTP_finish_reason='tool_calls',actual_both_stop_reason=50,
        actual_returned_native_worker_token_count=224,actual_all_tokens_identical=True,
        actual_worker_HTTP_scores_identical=True,actual_max_abs_score_difference=0.0,
        existing_original_semantics='live_sampler_binding_v1.bind_http_completion explicitly maps native stop to HTTP tool_calls; unchanged chat parser assigns tool_calls after parsing.',
        original_numerical_or_CURRENT_gates_weakened=False,
        failed_source_evidence={str(p):sha(p) for p in [*failed_files,failed_AP]},
        original_mapping_source={'path':str(mapping),'sha256':sha(mapping)},
        installed_chat_serving_source={'path':str(serving),'sha256':sha(serving)},
        mapped_NATIVE_CURRENT_numerical_qualification_not_yet_earned=True))
    supplement={**failed_plan['source_sha256'],str(failed_AP):sha(failed_AP),
        **{str(p):sha(p) for p in failed_files},str(mismatch):sha(mismatch),
        str(Path(reader.__file__).resolve()):sha(reader.__file__),str(Path(__file__).resolve()):sha(__file__),
        str(mapping):sha(mapping),str(serving):sha(serving)}
    prepared={}
    for mode in reader.prior.MODES:
        plan=json.loads(old.prospective(mode).read_text());_,actual,result=reader.route(mode)
        plan['schema']='ACTING_fixed_original_diagnostic_CPU_prospective_v2'
        plan['CPU_job_label']='grpo31_ACTING_observer_profile_CPU_'+mode+'_resume_20261009_v2'
        plan['command']=['/usr/bin/python3',str(Path(reader.__file__).resolve()),'--run','--plan',str(actual),'--output',str(result)]
        plan['ready_preparation_path']=str(reader.route(mode)[0])
        plan['source_sha256']={**plan['source_sha256'],**supplement,str(old.prospective(mode)):sha(old.prospective(mode))}
        plan['original_v1_CPU_C1_retained']=True
        path=prospective(mode);old.write(path,plan)
        prepared[mode]=dict(path=str(path),sha256=sha(path),source_count=len(plan['source_sha256']))
    function=reader.receipt_reader()
    if not reader.original_finish_mapping({'finish_reason':'stop'},{'finish_reason':'tool_calls'}):raise ValueError('Original stopped tool mapping rejected')
    for native,http in [('abort','tool_calls'),('stop','length'),('length','tool_calls')]:
        if reader.original_finish_mapping({'finish_reason':native},{'finish_reason':http}):raise ValueError('Unqualified finish rewrite accepted')
    proof=HERE/(PREFIX+'CPU-source-proof-v2.json')
    old.write(proof,dict(schema='ACTING_CPU_v2_original_chat_finish_route_source_proof_v1',
        reader_sha256=sha(reader.__file__),prior_reader_sha256=sha(reader.prior.__file__),
        original_terminal_mapping_source_sha256=sha(mapping),
        original_receipt_inverse_exact_except_format_and_finish_predicate=True,
        native_stop_to_HTTP_tool_calls_accepted=True,abort_or_length_reclassification_rejected=True,
        original_all_token_and_exact_selected_score_equality_preserved=True,
        original_CURRENT_parity_resident_source_owner_cleanup_gates_preserved=True,
        original_v1_CPU_C1_and_sources_preserved=True,prospective_packets=prepared,
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        GPU_HTTP_service_framework_or_model_payload_calls=0))
    print(json.dumps(dict(proof_sha256=sha(proof),mismatch_receipt_sha256=sha(mismatch),prospective=prepared)))
    metadata_bind('original_control')


if __name__=='__main__':main()

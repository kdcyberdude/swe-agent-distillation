"""Isolate the native executor in the verified, failed E2B eager canary."""
import argparse
import copy
import json
from pathlib import Path

import inference_adk_e2b_eager_canary_v2 as original
from inference_adk_request_screen import sha


def contract(spec):
    path=Path(spec['executor_control_base'])
    if sha(path)!=spec['executor_control_base_sha256']:raise ValueError('Executor control configuration changed')
    base=json.loads(path.read_text());path=Path(spec['executor_control_audit'])
    if sha(path)!=spec['executor_control_audit_sha256']:raise ValueError('Executor control evidence changed')
    audit=json.loads(path.read_text())
    if not (audit['completed'] and audit['actual_native_worker_UUID_PID_DP_rank_verified'] and
            audit['completed_responses']==6 and audit['zero_preemptions'] and
            audit['native_correct_candidate_incorrect']==[dict(repeat=0,index=408),dict(repeat=0,index=85)]):
        raise ValueError('Require the independently closed known-loss control and actual routing')
    actual=copy.deepcopy(spec['overrides']);expected=copy.deepcopy(base['overrides']);flags=actual['vllm_extra_args']
    if flags.count('--distributed-executor-backend')!=1 or flags[flags.index('--distributed-executor-backend')+1]!='uni':
        raise ValueError('Isolate only the explicit native uni executor')
    i=flags.index('--distributed-executor-backend');del flags[i:i+2];actual.pop('port');expected.pop('port')
    if actual!=expected or any(spec[k]!=base[k] for k in ('image_id','serving_gpu_uuids','prepared_sources_sha256',
            'reference_sha256','requests','identity_bundle','identity_source_sha256')):
        raise ValueError('Preserve every original serving/precision/reference/identity setting except the executor')


def run(args,spec):
    contract(spec);original.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

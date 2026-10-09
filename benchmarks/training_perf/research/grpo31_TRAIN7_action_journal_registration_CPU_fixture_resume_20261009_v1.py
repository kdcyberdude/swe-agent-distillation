"""Cheap synthetic API semantics for real capacity/episode request distinction."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v2 as writer

H=Path(__file__).resolve().parent

def request(native,capacity=False):
    return SimpleNamespace(req_id=native,prompt_token_ids=[2]+[235]*16383 if capacity else [2,3,4],
        sampling_params=SimpleNamespace(n=1,ignore_eos=capacity,max_tokens=16384 if capacity else 2048,seed=42 if capacity else 2026092902))

def emit(journal,native):
    meta=journal.requests[native]
    raw=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',native_request_id=native,position=0,
        prompt_token_count=meta['registered_prompt_token_count'],prompt_sha256=meta['registered_prompt_sha256'],
        policy_version='base',selected_token_id=17,current_native_logprob=-.5)
    raw_name=journal.write('current-head-raw',native,0,raw)
    ordinary=dict(raw,sampled_token_id=17)
    journal.write('worker',native,0,ordinary)
    committed=dict(raw,raw_current_receipt=raw_name,raw_current_receipt_sha256=writer.streamed_sha(journal.capture/raw_name))
    journal.write('current-head-worker',native,0,committed)

def main():
    writer.require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 source-only fixture')
    began=time.monotonic();scratch=H/'grpo31-TRAIN7-journal-registration-source-fixture-v1'
    scratch.mkdir(mode=0o700);(scratch/'capture').mkdir(mode=0o700)
    binding=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',activation_nonce='SYNTHETIC-NONCE',
        policy_version='base',source_vector_sha256='1'*64,writer_source_sha256=writer.streamed_sha(writer.__file__))
    journal=writer.RequestJournals(scratch,lambda *args:None,binding,403570688,32*2**30)
    journal.register_request(request('cmpl-capacity-inert',True))
    writer.require(journal.requests['cmpl-capacity-inert']['requested_max_output_tokens']==16384,'Capacity uses unchanged native16384 ceiling')
    emit(journal,'cmpl-capacity-inert');journal.finish('cmpl-capacity-inert')
    journal.register_request(request('chatcmpl-episode-A'));journal.register_request(request('chatcmpl-episode-B'))
    emit(journal,'chatcmpl-episode-A');emit(journal,'chatcmpl-episode-B')
    bfd=journal.contexts['chatcmpl-episode-B']['fd'];journal.finish('chatcmpl-episode-A');os.fstat(bfd)
    journal.finish('chatcmpl-episode-B');journal.require_committed_worker_return()
    invalid=[request('cmpl-second-capacity',True),request('chatcmpl-over-limit'),request('chatcmpl-reused')]
    invalid[1].sampling_params.max_tokens=2049;invalid[2].req_id='chatcmpl-episode-A'
    rejected=[]
    for req in invalid:
        try:journal.register_request(req)
        except ValueError as exc:rejected.append(str(exc))
        else:raise ValueError('Invalid capacity/output/reuse registration accepted')
    rows=[]
    for folder in sorted((scratch/'action-journals').iterdir()):
        install=json.loads((folder/'install.json').read_text());complete=json.loads((folder/'completed.json').read_text())
        frames,tail=writer.codec.recover((folder/'actions.journal').read_bytes(),install['binding'])
        writer.require(tail is None and len(frames)==complete['successful_action_fsync_ack_count']==1
            and complete['last_acknowledged_frame_sha256']==frames[-1]['frame_sha256'],'Original frame/fsync marker contract')
        for row in frames[0]['records']:writer.require((scratch/'capture'/row['name']).read_bytes()==row['payload'],'Original record bytes')
        rows.append({'role':install['binding']['original_request_role'],'cap':install['binding']['requested_max_output_tokens'],'synthetic_actions':1})
    proc={line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
        if line.startswith(('VmPeak:','VmHWM:','VmRSS:','VmSize:'))}
    result=dict(schema='TRAIN7_journal_registration_source_fixture_v1',status='SOURCE_API_CAPACITY_EPISODE_AND_BYTES_PASS',
        synthetic_only=True,native_model_or_actual_capacity_or_episode_proof=False,requests=rows,negatives=rejected,
        two_independent_episode_contexts_and_finish=True,original_CAPACITY16384_and_ACTING2048_enforced=True,
        same_original_frame_source_parser_and_exact_materialized_bytes=True,existing_failed_fsync_fixture_reused=True,
        no_framework_GPU_HTTP_services_model_numeric_witness_reads=True,
        CPU={'affinity':[45],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'proc_status':proc,'seconds':time.monotonic()-began},
        source_sha256={str(p):writer.streamed_sha(p) for p in [Path(__file__).resolve(),Path(writer.__file__),Path(writer.codec.__file__)]})
    path=H/'grpo31-TRAIN7-journal-registration-source-fixture-result-v1.json'
    with path.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps({'path':str(path),'sha256':writer.streamed_sha(path),'CPU':result['CPU']}))

if __name__=='__main__':main()

"""Bounded source-only synthetic request/commit/error fixtures; no native calls."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import grpo31_TRAIN7_action_journal_requests_resume_20261009_v1 as writer

HERE=Path(__file__).resolve().parent


def triple(native,position,prompt,prompt_hash):
    common=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',native_request_id=native,
        position=position,prompt_token_count=prompt,prompt_sha256=prompt_hash,policy_version='base')
    raw={**common,'selected_token_id':17+position,'current_native_logprob':-.5-position}
    ordinary={**common,'sampled_token_id':17+position}
    return raw,ordinary


def main():
    if os.sched_getaffinity(0)!={45}:raise ValueError('CPU45 source fixture')
    began=time.monotonic();scratch=HERE/'grpo31-TRAIN7-action-journal-request-source-fixture-v1'
    scratch.mkdir(mode=0o700);(scratch/'capture').mkdir(mode=0o700)
    binding=dict(pid=os.getpid(),invocation_id='SYNTHETIC-INERT-INVOCATION',activation_nonce='SYNTHETIC-NONCE',
        policy_version='base',source_vector_sha256='1'*64,writer_source_sha256=writer.streamed_sha(writer.__file__))
    sides=[];multiplexer=writer.RequestJournals(scratch,lambda *args:sides.append(args),binding,2048*writer.MAX_FRAME_BYTES,2**31)
    if (scratch/'action-journals').exists():raise ValueError('Eager API/inspection journal')
    multiplexer.finish('internal-inert-warmup');multiplexer.write('terminal','internal-inert-warmup',0,{})
    expected={};inputs={}
    for native,prompt,tag in [('native-A',1024,'a'),('native-B',2048,'b')]:
        inputs[native]=triple(native,0,prompt,tag*64)
        name=multiplexer.write('current-head-raw',native,0,inputs[native][0])
        expected[name]=writer.codec.canonical(inputs[native][0])
    for native in ('native-A','native-B'):
        raw,ordinary=inputs[native]
        name=multiplexer.write('worker',native,0,ordinary);expected[name]=writer.codec.canonical(ordinary)
        raw_name=f'current-head-raw-{os.getpid()}-{hashlib.sha256(native.encode()).hexdigest()[:24]}-0.json'
        committed={**raw,'raw_current_receipt':raw_name,'raw_current_receipt_sha256':hashlib.sha256(expected[raw_name]).hexdigest()}
        name=multiplexer.write('current-head-worker',native,0,committed);expected[name]=writer.codec.canonical(committed)
    bfd=multiplexer.contexts['native-B']['fd'];multiplexer.finish('native-A');os.fstat(bfd)
    if 'native-A' not in multiplexer.closed or 'native-B' not in multiplexer.contexts:raise ValueError('Finish closes another native request')
    multiplexer.require_committed_worker_return();multiplexer.finish('native-B')
    qualified=[]
    for folder in sorted((scratch/'action-journals').iterdir()):
        installed=json.loads((folder/'install.json').read_text());complete=json.loads((folder/'completed.json').read_text())
        actions,tail=writer.codec.recover((folder/'actions.journal').read_bytes(),installed['binding'])
        if tail is not None or len(actions)!=complete['successful_action_fsync_ack_count']!=1:raise ValueError('Executed per-request exact frame/ack')
        if complete['last_acknowledged_frame_sha256']!=actions[-1]['frame_sha256'] or complete['complete_frame_alone_proves_fsync_return'] is not False:raise ValueError('Ack/chain semantics')
        for row in actions[0]['records']:
            if (scratch/'capture'/row['name']).read_bytes()!=row['payload'] or expected[row['name']]!=row['payload']:raise ValueError('Original exact staged record bytes')
        qualified.append(dict(native=installed['binding']['native_request_id'],prompt=installed['binding']['prompt_token_count'],actions=1))
    failure=scratch/'failure';failure.mkdir(mode=0o700);(failure/'capture').mkdir(mode=0o700)
    fault=writer.RequestJournals(failure,lambda *args:None,binding,2048*writer.MAX_FRAME_BYTES,2**31)
    native='native-fsync-failure';raw,ordinary=triple(native,0,3072,'c'*64)
    raw_name=fault.write('current-head-raw',native,0,raw);fault.write('worker',native,0,ordinary)
    committed={**raw,'raw_current_receipt':raw_name,'raw_current_receipt_sha256':writer.streamed_sha(failure/'capture'/raw_name)}
    ctx=fault.contexts[native];saved=os.fsync
    def failed_fsync(fd):
        if fd==ctx['fd']:raise OSError('Synthetic retained post-write fsync failure')
        return saved(fd)
    os.fsync=failed_fsync
    try:
        try:fault.write('current-head-worker',native,0,committed)
        except OSError:pass
        else:raise ValueError('Failed fsync accepted')
    finally:os.fsync=saved
    actions,tail=writer.codec.recover(ctx['path'].read_bytes(),ctx['binding'])
    if len(actions)!=1 or tail is not None or ctx['acked']!=0 or len(ctx['pending'])!=3 or (ctx['folder']/'completed.json').exists():raise ValueError('Valid bytes earned unexecuted fsync acknowledgement')
    for function in [lambda:fault.require_committed_worker_return(),lambda:fault.finish(native)]:
        try:function()
        except ValueError:pass
        else:raise ValueError('Pending failed action earned worker return or native completion')
    os.close(ctx['fd'])
    try:multiplexer.finish('native-A')
    except ValueError:pass
    else:raise ValueError('Duplicated completed native finish accepted')
    paths=[Path(__file__).resolve(),Path(writer.__file__).resolve(),Path(writer.original.__file__).resolve(),Path(writer.codec.__file__).resolve()]
    proc={line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
        if line.startswith(('VmPeak:','VmHWM:','VmRSS:','VmSize:'))}
    result=dict(schema='TRAIN7_journal_request_source_synthetic_fixture_v1',default_off=True,dispatch_admitted=False,
        two_interleaved_independent_requests=qualified,all_original_materialized_bytes_equal=True,
        first_native_finish_leaves_second_fd_open=True,no_eager_inspection_journal=True,
        failed_fsync_retains_valid_frame_but_zero_ack_and_three_pending_records=True,
        pending_worker_return_and_native_finish_rejected=True,duplicate_completed_native_finish_rejected=True,
        synthetic_reference_only=True,no_framework_GPU_HTTP_service_actual_numeric_witness_calls=True,
        original_native_lifecycle_hook_and_SUMMARY_integration_unearned=True,full_recipe_dispatch_ready=False,
        per_request_source_hard_frame_bytes=writer.MAX_FRAME_BYTES,per_request2048_source_frame_ceiling_bytes=2048*writer.MAX_FRAME_BYTES,
        source_sha256={str(path):writer.streamed_sha(path) for path in paths},retained_scratch=str(scratch),
        CPU=dict(affinity=[45],seconds=time.monotonic()-began,AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],proc_status=proc))
    report=HERE/'grpo31-TRAIN7-action-journal-request-source-fixture-result-v1.json'
    with report.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(source_fixture_result_path=str(report),source_fixture_result_sha256=writer.streamed_sha(report),CPU=result['CPU'])))


if __name__=='__main__':main()

"""Bounded cached31 SFT pilot with measured GPU4/GPU0 attention sharing.

Keep the original six documents, useful work, clipping, BF16 AdamW, allocator
and physical caps. Native per-operation FP64 and matched quality remain gates;
the user's trajectory diagnostics policy applies without retroactive passes.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_KV_peer_stage as stages
except ImportError:
    import large_sft_KV_peer_stage as stages

parent=stages.parent
base=parent.base


SEAMS=(
    ('    try:\n        stage_index=',
     '    try:\n        _peer.initialize(torch,dist,rank,plan)\n        stage_index='),
    ("                    elif kind=='recvB':\n                        incoming=",
     "                    elif kind=='recvB':\n                        execution.before_backward_receive(start,end)\n                        incoming="),
    ('        dist.destroy_process_group();signal.alarm(0)',
     '        _peer.close(rank,execution)\n        dist.destroy_process_group();signal.alarm(0)'),
)


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1 and after not in changed
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Original clipped Adam/gradient routing/data/clock source inverse'
    return changed


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':stages.Stage})
_scope={**parent._scope,'layers':_layers,'_peer':stages,'__doc__':__doc__}
exec(compile(source(),__file__+':two_global_services_before_helper_stage_receive','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    with parent.setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof;base.write(path,result)


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['KV_peer_service_pair']==[4,0] and 0<=plan['KV_peer_service_nonce']<2**62
    record=plan['KV_peer_service_operation_admission'];assert base.sha(record['path'])==record['sha256']
    admission=base.read(record['path'])
    assert admission['peer_service_admitted'] and admission['fixed_FP64_metric_gates']==96
    assert admission['all288_request_response_wire_payload_hashes_and_cursors_match']
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.observer.parent.parent.parent.launch.normalized_main(_main,__file__)


def audit_source():
    original=parent.parent.parent.parent.audit_source()
    before='statistics.planes(TOKENS[document])*4'
    after='statistics.planes(TOKENS[document])*(3 if rank==4 else 4)'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


# Preserve the full prospective/storage/resource audit; account for the three
# retained source heads only on GPU4. The helper has no probability cache.
_closed31=parent.parent.parent
_audit={**_closed31._audit}
exec(compile(audit_source(),__file__+':source_three_heads_other_stages_four','exec'),_audit)
_common=FunctionType(_closed31._validate_common.__code__,{**_closed31._validate_common.__globals__,
    'validate_plan':validate_plan,'_audit_scope':_audit},'validate_results')
_storage=FunctionType(_closed31._validate_storage.__code__,{**_closed31._validate_storage.__globals__,'_validate':_common},'validate_results')
_validate31=FunctionType(_closed31.validate_results.__code__,{**vars(_closed31),'_validate_storage':_storage},'validate_results')
_read31=FunctionType(_closed31.readout.__code__,{**vars(_closed31),'validate_results':_validate31},'readout')
_expand=FunctionType(parent.parent.readout.__code__,{**vars(parent.parent),'parent':SimpleNamespace(readout=_read31)},'readout')
_profile=FunctionType(parent.observer.readout.__code__,{**vars(parent.observer),'parent':SimpleNamespace(readout=_expand),'validate_plan':validate_plan},'readout')
_cache=FunctionType(parent.setup_audit._readout.__code__,{**parent.setup_audit._readout.__globals__,
    'parent':SimpleNamespace(readout=_profile),'validate_plan':validate_plan},'readout')


def readout(directory):
    report=_cache(directory)
    job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    results=[base.read(directory/f'worker/rank{rank}.result.json') for rank in range(6)]
    count=0
    for repetition in range(3):
        for document in range(6):
            source=results[4]['rows'][repetition]['documents'][document]['execution']['KV_peer_service']
            helper=results[0]['rows'][repetition]['documents'][document]['execution']['KV_peer_service']
            assert source==helper and [row['layer'] for row in source]==[41,47]
            for row in source:
                assert row['case']==(repetition*6+document)*60+row['layer']
                assert row['total']==plan['operation']['actual_tokens'][document]
                assert row['calls']==32 and row['position']==0 and not row['verify'] and not row['zero']
                count+=row['calls']
            for rank in (1,2,3,5):assert results[rank]['rows'][repetition]['documents'][document]['execution']['KV_peer_service']==[]
    assert count==1152
    return {**report,'schema':'large_sft_KV_peer_pipeline_readout_v1','KV_peer_packets_checked':count,
        'scope':__doc__,'MFU_qualified':False,'training_quality_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()

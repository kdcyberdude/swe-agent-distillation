"""Retry the canonical31-cache worker with measured expandable CUDA storage.

Keep its arithmetic, schedule and memory limits. Require the closed six-rank
allocator/transport canary and record actual routing-buffer storage. Preserve
a full allocator snapshot on error, without enabling allocation-history traces.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_lossless31_KV_pipeline as parent
    from . import large_sft_expandable_NCCL_canary as canary
except ImportError:
    import large_sft_lossless31_KV_pipeline as parent
    import large_sft_expandable_NCCL_canary as canary

base=parent.base


def record_allocator(namespace):
    torch=namespace['torch'];rank=namespace['rank'];plan=namespace['plan']
    assert os.environ.get('PYTORCH_ALLOC_CONF')==canary.CONFIG==plan['allocator_configuration']
    assert torch.version.git_version==plan['expandable_allocator_torch_commit']
    assert canary.expandable_storage(torch,namespace['send'])
    namespace['report']['expandable_allocator']=dict(configuration=canary.CONFIG,
        torch_commit=torch.version.git_version,NCCL_version=list(torch.cuda.nccl.version()),
        routing_buffer_storage_is_expandable=True,rank=rank)


def retain_failure_snapshot(namespace):
    torch=namespace['torch'];rank=namespace['rank']
    segments=torch.cuda.memory_snapshot(include_traces=False)
    path=namespace['output']/f'rank{rank}.allocator_snapshot.json'
    base.write(path,segments)
    namespace['report']['failure_allocator_snapshot']=dict(path=str(path),sha256=base.sha(path))


SEAMS=[
    ('        slots=[routing.document_slots(send,description,rank,document) for document in range(6)]',
     '        _record_allocator(locals())\n'
     '        slots=[routing.document_slots(send,description,rank,document) for document in range(6)]',1),
    ("        report['error']=f'{type(error).__name__}: {error}';publish();raise",
     "        report['error']=f'{type(error).__name__}: {error}'\n"
     '        _retain_failure_snapshot(locals());publish();raise',1),
]


def source():
    return parent.parent.compressed.parent.stage.fast.local.attention.replace(parent.parent.worker_source(),SEAMS)


_scope={**parent.rank_main.__globals__,'_record_allocator':record_allocator,
    '_retain_failure_snapshot':retain_failure_snapshot,'__doc__':__doc__}
exec(compile(source(),__file__+':expandable_storage_witness','exec'),_scope)
rank_main=_scope['rank_main']


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['allocator_configuration']==canary.CONFIG
    reference=plan['expandable_NCCL_canary_admission'];assert base.sha(reference['path'])==reference['sha256']
    admission=base.read(reference['path'])
    assert admission['admitted'] and admission['all6_actual_expandable_storage_and_original_AVG_bytes']
    assert admission['all_stage_edges_directions_and_natural_tails_exact']
    assert admission['allocator_configuration']==canary.CONFIG
    assert admission['torch_commit']==plan['expandable_allocator_torch_commit']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.parent.launch.normalized_main(_main,__file__)


def readout(directory):
    report=parent.readout(directory);job=base.read(directory/'job.json')
    plan=base.read(job['command'][job['command'].index('--plan')+1]);validate_plan(plan)
    assert job['environment']['PYTORCH_ALLOC_CONF']==canary.CONFIG
    proofs=[]
    for rank in range(6):
        proof=base.read(directory/f'worker/rank{rank}.result.json')['expandable_allocator']
        assert proof['rank']==rank and proof['configuration']==canary.CONFIG
        assert proof['torch_commit']==plan['expandable_allocator_torch_commit']
        assert proof['NCCL_version']==[2,29,7] and proof['routing_buffer_storage_is_expandable']
        proofs.append(proof)
    return {**report,'schema':'large_sft_expandable31_KV_pipeline_pilot_readout_v1',
        'expandable_allocator_rank_proofs':proofs,'scope':__doc__}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()

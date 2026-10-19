"""Prospective19-cache canonical pipeline; no arithmetic change or promotion.

Require closed compressed-cache decoder proofs before dispatch. More device
MLP caches reduce host traffic and leave room for future token overlap; this
worker still executes the original one-document-at-a-time schedule.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_qualified_trajectory_pipeline as parent
    from . import large_sft_lossless_MLP_stage as compressed
except ImportError:
    import large_sft_qualified_trajectory_pipeline as parent
    import large_sft_lossless_MLP_stage as compressed

base=parent.base
GPU_MLP=(7,8,15,16,18,19,26,27,28,37,38,39,40,43,44,46,56,57,58)
_original=parent.parent.original.parent
_schedule=SimpleNamespace(**{**vars(_original.schedule),'GPU_MLP':GPU_MLP})
_layers=SimpleNamespace(**{**vars(_original.layers),'Stage':compressed.Stage})


def private_validator(module,parent_name,replacement):
    function=FunctionType(module.validate_plan.__code__,{**vars(module),parent_name:replacement},'validate_plan')
    return SimpleNamespace(**{**vars(module),'validate_plan':function})


# Keep every parent check, with the actual nineteen-cache geometry visible to
# the original geometry validator. No validation through a substituted plan.
_geometry=private_validator(_original,'schedule',_schedule)
_diagnostics=private_validator(parent.parent.original,'parent',_geometry)
_canonical=private_validator(parent.parent,'original',_diagnostics)
_protocol=private_validator(parent,'parent',_canonical)


def validate_plan(plan):
    checked=_protocol.validate_plan(plan)
    assert plan['lossless_GPU_MLP'] is True and plan['token_GPU_MLP']==list(GPU_MLP)
    assert plan['effective_allocator_caps_bytes']=={str(rank):(28 if rank in (0,1,5) else 22)*2**30 for rank in range(6)}
    record=plan['lossless_MLP_stage_admission'];assert base.sha(record['path'])==record['sha256']
    admission=base.read(record['path'])
    assert admission['admitted'] and admission['both_architectures_closed']
    assert admission['all_native_output_input_and12LoRA_bytes'] and admission['all12_cache_scopes_closed']
    assert admission['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    control=plan['prospective_pipeline_pilot_acceptance'];assert base.sha(control['path'])==control['sha256']
    evidence=base.read(control['path'])
    assert evidence['passed'] and evidence['all3_actual_updates_finite_and_identical_across_ranks']
    assert evidence['records']['job']==plan['baseline_pipeline_job']
    return checked


ALLOCATOR_SEAMS=[
    ('    torch.cuda.set_per_process_memory_fraction(cap/props.total_memory,rank)',
     '    effective_cap=cap-(2**30 if rank in (2,3,4) else 0)\n'
     '    torch.cuda.set_per_process_memory_fraction(effective_cap/props.total_memory,rank)',1),
    ('    def publish():\n',
     "    report['effective_allocator_cap_bytes']=effective_cap\n"
     "    report['allocator_headroom_bytes']=cap-effective_cap\n"
     '    def publish():\n',1),
    ("        assert report['peak_GPU_allocated_bytes']<=cap and report['peak_GPU_reserved_bytes']<=cap",
     "        assert report['peak_GPU_allocated_bytes']<=cap and report['peak_GPU_reserved_bytes']<=cap\n"
     "        assert report['peak_GPU_allocated_bytes']<=effective_cap and report['peak_GPU_reserved_bytes']<=effective_cap",1),
]


def worker_source():
    return compressed.parent.stage.fast.local.attention.replace(parent.source(),ALLOCATOR_SEAMS)


_worker={**parent.rank_main.__globals__,'schedule':_schedule,'layers':_layers}
exec(compile(worker_source(),__file__+':physical_memory_headroom','exec'),_worker)
rank_main=_worker['rank_main']
_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.launch.normalized_main(_main,__file__)


def check_storage(cache,enabled):
    assert cache['lossless_GPU_MLP'] is enabled and cache['raw_host_BF16'] is True
    assert cache['raw_BF16'] is (not enabled) and cache['floating_point_cache_arithmetic_changed'] is False
    assert cache['MLP_codec_encodes']==cache['MLP_codec_decodes']==(32 if enabled else 0)
    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
    peak=cache['peak_GPU_MLP_encoded_bytes']
    if enabled:assert 0<peak<=cache['total_tokens']*48384*2*1.015625
    else:assert peak==0


def audit_source():
    return compressed.parent.stage.fast.local.attention.replace(parent._audit_source,[
        ("                    assert cache['closed'] and cache['raw_BF16'] and cache['copy_events']==64",
         "                    assert cache['closed'] and cache['copy_events']==64\n"
         "                    check_storage(cache,layer['index'] in schedule.GPU_MLP)",1),
        ("                    assert cache['GPU_MLP_capacity_bytes']==(32212*48384*2 if GPU_MLP else 0)",
         "                    assert cache['GPU_MLP_capacity_bytes']==0",1),
    ])


_audit={**parent._audit_scope,'schedule':_schedule,'check_storage':check_storage}
exec(compile(audit_source(),__file__+':compressed_storage_work_audit','exec'),_audit)
_validate=FunctionType(parent.validate_results.__code__,{**vars(parent),'validate_plan':validate_plan,
    '_audit_scope':_audit},'validate_results')


def validate_results(plan,results):
    report=_validate(plan,results)
    for result in results:
        expected=(28 if result['rank'] in (0,1,5) else 22)*2**30
        assert result['effective_allocator_cap_bytes']==expected
        assert result['allocator_headroom_bytes']==result['allocator_cap_bytes']-expected
        assert result['peak_GPU_allocated_bytes']<=expected and result['peak_GPU_reserved_bytes']<=expected
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:check_storage(layer['value_cache'],layer['index'] in GPU_MLP)
    return {**report,'GPU_cached_MLP_layers':list(GPU_MLP),'lossless_device_MLP_cache_scopes_checked':19*6*3}


def readout(directory):
    function=FunctionType(parent.parent.losses.readout.__code__,{**vars(parent.parent.losses),
        'validate_results':validate_results},'readout')
    report=function(directory)
    report.update(schema='large_sft_lossless19_MLP_pipeline_pilot_readout_v1',scope=__doc__,
        numerical_qualified=False,training_quality_qualified=False,sustained600s_qualified=False)
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()

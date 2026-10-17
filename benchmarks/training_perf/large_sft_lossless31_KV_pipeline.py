"""Canonical31-cache pilot with native local K/V lookahead and forward packs.

Combine separately byte-proved storage/forward changes. Keep one full document
at a time, the original objective/optimizer and the user's quality protocol.
No stage operation result alone admits model memory fit or useful MFU.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_lossless_MLP_pipeline as parent
    from . import large_sft_lossless_KV_stage as rings
    from . import large_sft_global_native_pack_layer as packing
except ImportError:
    import large_sft_lossless_MLP_pipeline as parent
    import large_sft_lossless_KV_stage as rings
    import large_sft_global_native_pack_layer as packing

base=parent.base
GPU_MLP=(4,6,7,8,13,14,15,16,18,19,24,25,26,27,28,34,36,37,38,39,40,42,43,44,45,46,54,55,56,57,58)
assert len(GPU_MLP)==31 and all(index%6!=5 for index in GPU_MLP)
_schedule=SimpleNamespace(**{**vars(parent._original.schedule),'GPU_MLP':GPU_MLP})
_geometry=parent.private_validator(parent._original,'schedule',_schedule)
_diagnostics=parent.private_validator(parent.parent.parent.original,'parent',_geometry)
_canonical=parent.private_validator(parent.parent.parent,'original',_diagnostics)
_protocol=parent.private_validator(parent.parent,'parent',_canonical)
_validate_storage_plan=FunctionType(parent.validate_plan.__code__,{**vars(parent),
    'GPU_MLP':GPU_MLP,'_protocol':_protocol},'validate_plan')

_global_init=FunctionType(packing.GlobalLayer.__init__.__code__,
    {**packing.GlobalLayer.__init__.__globals__,'values':rings._fields},'__init__')
_global_init.__kwdefaults__=packing.GlobalLayer.__init__.__kwdefaults__


class GlobalLayer(packing.GlobalLayer):
    __init__=_global_init


_stage_layers=SimpleNamespace(**{**vars(rings._layers),'GlobalLayer':GlobalLayer})
_stage_init=FunctionType(rings.Stage.__init__.__code__,{**rings.Stage.__init__.__globals__,'parent':_stage_layers},'__init__')
_stage_init.__kwdefaults__=rings.Stage.__init__.__kwdefaults__
_global=SimpleNamespace(**{**vars(packing.global_layer),'provider':packing.provider})
_fast=SimpleNamespace(**{**vars(packing.parent.stage.fast),'global_layer':_global})
_reset_frames=FunctionType(rings.parent.reset_frames.__code__,{**rings.parent.reset_frames.__globals__,'fast':_fast},'reset')
_reset=FunctionType(rings.Stage.reset.__code__,{**rings.Stage.reset.__globals__,'reset_frames':_reset_frames},'reset')


class Stage(rings.Stage):
    __init__=_stage_init
    reset=_reset

    def finish(self):
        report=super().finish();indices=[]
        for layer in self.layers:
            if layer.index%6!=5:continue
            export=layer.frame.forward_operation.__globals__['_native_probability']
            assert export.__code__.co_consts==(None,False),'Global reset lost native probability parts'
            indices.append(layer.index)
        return {**report,'global_native_probability_parts_layers':indices}


def validate_plan(plan):
    checked=_validate_storage_plan(plan)
    assert plan['local_KV_ring'] is True and plan['global_native_probability_parts_forward'] is True
    for key in ('canonical_lossless_KV_stage_admission','native_pack_decoder_admission'):
        record=plan[key];assert base.sha(record['path'])==record['sha256']
        admission=base.read(record['path']);assert admission['admitted']
        assert admission['checkpoint_layer_scalar_sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        if key=='canonical_lossless_KV_stage_admission':
            assert admission['both_architectures_closed'] and admission['all_native_bytes_and_debug_then_nondebug_passed']
        else:assert admission['all2_canonical_native_pack_decoder_jobs_closed']
        for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    return checked


_layers=SimpleNamespace(**{**vars(parent._layers),'Stage':Stage})
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,
    'schedule':_schedule,'layers':_layers,'__doc__':__doc__},'rank_main')
_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')
main=parent.parent.parent.launch.normalized_main(_main,__file__)

_audit={**parent._audit,'schedule':_schedule}
_audit['validate_results']=FunctionType(parent._audit['validate_results'].__code__,_audit,'validate_results')
_validate_common=FunctionType(parent._validate.__code__,{**parent._validate.__globals__,
    'validate_plan':validate_plan,'_audit_scope':_audit},'validate_results')
_validate_storage=FunctionType(parent.validate_results.__code__,{**vars(parent),'_validate':_validate_common,
    'GPU_MLP':GPU_MLP},'validate_results')


def validate_results(plan,results):
    report=_validate_storage(plan,results);cached=local=global_scopes=0
    for result in results:
        _,first,last=next(row for row in plan['token_stages'] if row[0]==result['rank'])
        for row in result['rows']:
            for document in row['documents']:
                execution=document['execution']
                assert execution['global_native_probability_parts_layers']==[i for i in range(first,last) if i%6==5]
                for layer in execution['layers']:
                    cached+=int(layer['value_cache']['lossless_GPU_MLP'])
                    if layer['index']%6==5:global_scopes+=1;continue
                    proof=layer['native_QKV_lookahead']
                    assert proof['prepares']==proof['discarded_O_stubs']==31
                    assert proof['base_captures']==proof['base_hits']==93 and proof['fresh_base_outputs']==3
                    assert proof['base_debug_native_checks']==0 and proof['debug_native_checks_preclude_performance_claim'] is False
                    assert proof['KV_ring_bytes']==2048*16*256*2*2 and proof['extra_root_events_joined']
                    assert proof['extra_root_H2D_bytes']==31*1024*5376*2
                    local+=1
    assert (cached,local,global_scopes)==(558,900,180)
    return {**report,'lossless_device_MLP_cache_scopes_checked':cached,
        'native_local_KV_lookahead_scopes_checked':local,'native_global_forward_dispatch_scopes_checked':global_scopes}


def readout(directory):
    losses=parent.parent.parent.losses
    function=FunctionType(losses.readout.__code__,{**vars(losses),'validate_results':validate_results},'readout')
    report=function(directory)
    report.update(schema='large_sft_lossless31_KV_pipeline_pilot_readout_v1',scope=__doc__,
        numerical_qualified=False,training_quality_qualified=False,sustained600s_qualified=False)
    return report


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()

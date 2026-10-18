"""Provisional two-update GPU3-only SM-headroom pilot with actual-input gates.

Original six-document work, async P2P, native31 prepared-only caches, BF16 VJPs,
loss/reduction/clip/Adam and caps are preserved. Warmup must qualify all42
actual forward geometries before measured updates. No quality/sustained claim.
"""
import argparse
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_marlin_resident_pipeline as parent,large_sft_marlin_margin_binding as margin
except ImportError:
    import large_sft_marlin_resident_pipeline as parent,large_sft_marlin_margin_binding as margin

base=parent.base
EXTRA={'SM_margin_control_plan','SM_margin_operation'}
METADATA={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
    'decision','scope','entry_script','readout_script'}


def core_plan(plan):return {k:v for k,v in plan.items() if k not in EXTRA}


def validate_plan(plan):
    control=parent.reference(plan['SM_margin_control_plan'])
    allowed=METADATA|EXTRA
    assert set(plan)-set(control)<=allowed
    assert all(plan.get(k)==value for k,value in control.items() if k not in allowed),'Unapproved recipe or resource change'
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Per-run artifact directory required'
    checked=parent.validate_plan(core_plan(plan))
    proof=parent.reference(plan['SM_margin_operation'])
    assert proof['all42_fixed_FP64_and_semantic_cases_passed'] and proof['missing_group_geometries_cost_passed']
    assert proof['tested_adapter_source_sha256']==base.sha(margin.candidate.__file__)
    assert proof['tested_binding_geometry_CPP_sha256']==base.sha(Path(margin.candidate.__file__).with_suffix('.cpp'))
    assert proof['tested_adapter_library_sha256']==base.sha(proof['adapter_library'])
    assert proof['tested_vllm_library_sha256']==base.sha(proof['vllm_library'])
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


SEAMS=[
    ('    import qat_actor_native_marlin_linear_v4 as native',
     '    import qat_actor_native_marlin_linear_v4 as native\n    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin'),
    ("            report['selective_BF16_FP32_VJP']=vjp_stats",
     "            report['selective_BF16_FP32_VJP']=vjp_stats\n"
     "            SM_margin=contexts.enter_context(_SM_margin.binding(torch,marlin,policy,weight_cache,rank=rank,operation=plan['SM_margin_operation'],output=output))\n"
     "            report['Marlin_SM_margin']=SM_margin.stats if rank==3 else SM_margin"),
    ('                if repetition==1:\n',
     '                if repetition==1:\n                    if rank==3:SM_margin.begin_measured_updates()\n'),
]


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


def record_profile(scope):
    parent.record_profile(scope)
    if scope['rank']==3:
        guard=scope['SM_margin']
        scope['report'].setdefault('Marlin_SM_margin_by_update',[]).append(dict(repetition=scope['repetition'],
            calls=guard.stats['calls'],checked_geometries=len(guard.checked),warmup_checks_enabled=guard.warmup))


_scope={**parent._scope,'_SM_margin':margin,'_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':same_native31_update_GPU3_SM_headroom','exec'),_scope)
_worker=_scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker},'rank_main')
cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def validate_results(plan,results):
    validate_plan(plan);report=parent.validate_results(core_plan(plan),results)
    for rank,result in enumerate(results):
        proof=result['Marlin_SM_margin']
        if rank!=3:
            assert proof==dict(active=False,physical_gpu=rank,calls=0,restored=True,scratch_retired=True)
            continue
        assert proof['active'] and proof['SM_count']==124 and proof['original_SM_count']==128
        assert proof['complete'] and proof['restored'] and proof['scratch_retired'] and not proof['failed']
        assert proof['scratch_bytes']==margin.candidate.SCRATCH*4 and proof['calls']==23040
        assert proof['workspace_bytes']==2048 and proof['workspace_retired']
        assert proof['actual_input_FP64_rows']==16 and proof['all_output_columns_checked']
        expected={(m,n,k) for m in margin.candidate.ROWS for n,k in margin.candidate.SHAPES}
        assert len(proof['checked_cases'])==42 and {tuple(r['shape']) for r in proof['checked_cases']}==expected
        for row in proof['checked_cases']:
            assert row['passed'] and row['native128_all_output_BF16_words_exact'] and margin.accurate(row['checks'])
            assert len(row['actual_input_rows'])==16 and row['actual_input_rows'][0]==0 and row['actual_input_rows'][-1]==row['shape'][0]-1
            assert row['checked_output_coordinates']==16*row['shape'][1]
        assert result['Marlin_SM_margin_by_update']==[dict(repetition=i,calls=(i+1)*7680,
            checked_geometries=42,warmup_checks_enabled=i==0) for i in range(3)]
    return {**report,'all42_actual_input_forward_geometries_FP64_checked':True,'all23040_GPU3_apply_calls_use124SMs':True,
        'original_prepared_owner_and_VJP_guards_preserved':True,'all_SM_margin_bindings_and_scratch_retired':True}


_readout=FunctionType(parent.readout.__code__,{**parent.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_GPU3_SM_margin_native31_model_pilot_v1','scope':__doc__,
        'forward_reduction_partition_changed':True,'MFU_qualified':False,'training_quality_qualified':False,'sustained600s_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()

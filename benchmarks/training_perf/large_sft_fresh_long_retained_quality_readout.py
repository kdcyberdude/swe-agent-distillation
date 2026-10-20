"""Pair one exact longer candidate/native endpoint; both seeds still required."""
import argparse
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_fresh_retained_quality_readout as parent
    from . import large_sft_fresh_long_retained_quality as runner
    from . import large_sft_fresh_native_long_quality_readout as native
    from . import large_sft_fresh_async_sustained_readout as pilot_reader
except ImportError:
    import large_sft_fresh_retained_quality_readout as parent
    import large_sft_fresh_long_retained_quality as runner
    import large_sft_fresh_native_long_quality_readout as native
    import large_sft_fresh_async_sustained_readout as pilot_reader

base=runner.base
quality=parent.quality
native_reader=SimpleNamespace(closed=native.closed,payload=native.parent.payload)


def compare(control,candidate):
    plan=candidate['plan'];native_plan=candidate['native_plan'];pilot=candidate['pilot_plan']
    assert control['passed'] and control['closed_original_native_control_complete']
    seed=plan['evaluation_seed'];updates=plan['retained_state']['completed_measured_updates']
    assert type(seed) is int and seed in (7,11) and control['seed']==native_plan['seed']==pilot['seed']==seed
    assert updates in (12,13) and control['updates']==native_plan['updates']==candidate['pilot_completed_updates']==updates
    assert pilot['updates']==20 and pilot['mode']=='sustained' and pilot['stopping_policy']=='first_all6_common600_after_warmup_max20_updates'
    assert plan['quality_fixture']==native_plan['quality_fixture']
    for key in ('checkpoint_identity','operation','GPU_UUIDs','expected_checkpoint_layer_scalar_sha256'):
        assert plan[key]==native_plan[key]==pilot[key],key
    assert plan['source_sha256'][plan['inputs']]==native_plan['source_sha256'][native_plan['inputs']]==pilot['source_sha256'][pilot['inputs']]
    assert control['initial_adapter_sha256']==candidate['pilot_initial_adapter_sha256']
    scorer=str(base.HERE/'large_sft_quality.py')
    assert plan['source_sha256'][scorer]==native_plan['source_sha256'][scorer]==pilot['source_sha256'][scorer]
    result=quality.paired_bootstrap(control['score']['per_repo'],candidate['score']['per_repo'])
    return dict(seed=seed,updates=updates,native_nll=control['score']['nll'],candidate_nll=candidate['score']['nll'],
        paired_heldout=result,matched_seed_and_actual_longer_update_identity_verified=True,
        longer_heldout_endpoint_passed=result['passed'],training_quality_qualified=False,
        multiple_seed_quality_qualified=False,MFU_qualified=False,gradient_trajectory_is_diagnostic_only=True)


SEAMS=[
    ("record=plan['retained_state']","record=plan['retained_state'];updates=record['completed_measured_updates'];assert updates in (12,13)"),
    ("native_reader.payload(Path(record['metadata']['path']).parent,state,2)","native_reader.payload(Path(record['metadata']['path']).parent,state,updates)"),
    ("result['source_completed_updates']==2","result['source_completed_updates']==updates"),
    ("pilot['passed'] and pilot['updates']==2","pilot['passed'] and pilot['updates']==updates"),
    ("pilot_initial_adapter_sha256=initial))","pilot_initial_adapter_sha256=initial,pilot_completed_updates=pilot['updates']))"),
    ("'large_sft_fresh_retained_quality_pair_v1'","'large_sft_fresh_long_retained_quality_pair_v1'"),
]


def source():
    original=inspect.getsource(parent.closed);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**parent.closed.__globals__,'runner':runner,'native_reader':native_reader,'pilot_reader':pilot_reader,'compare':compare,'__doc__':__doc__,'__file__':__file__}
exec(compile(source(),__file__+':same_closed_native_evaluation_and_exact_long_endpoint_pair','exec'),namespace)
closed=namespace['closed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--native',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed,args.native),indent=2,allow_nan=False)+'\n')

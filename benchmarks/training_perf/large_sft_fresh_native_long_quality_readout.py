"""Original native quality/initialization/state/source audit for12/13 updates."""
import argparse
import inspect
import json
from pathlib import Path

try:
    from . import large_sft_fresh_native_quality_readout as parent
    from . import large_sft_fresh_native_long_quality_run as runner
except ImportError:
    import large_sft_fresh_native_quality_readout as parent
    import large_sft_fresh_native_long_quality_run as runner

SEAMS=[
    ("Path(job['command'][1]).name=='large_sft_fresh_native_quality_run.py'",
     "Path(job['command'][1]).name=='large_sft_fresh_native_long_quality_run.py'"),
    ("assert plan['mode']=='pilot' and plan['attention']=='native' and plan['updates']==2 and plan['minimum_seconds']==0",
     "updates=plan['updates'];assert updates in (12,13)\n    assert plan['mode']=='pilot' and plan['attention']=='native' and plan['minimum_seconds']==0"),
    ("summary['updates']==2","summary['updates']==updates"),
    ("summary['peak_trainer_rss_bytes']<=192*2**30","summary['peak_trainer_rss_bytes']<=64*2**30"),
    ("len(result['rows'])==3","len(result['rows'])==updates+1"),
    ("result['optimizer_steps']==2","result['optimizer_steps']==updates"),
    ("result['raw_gathers']==360","result['raw_gathers']==120*(updates+1)"),
    ("payload(output,states[0],2)","payload(output,states[0],updates)"),
    ('for rep in range(3):','for rep in range(updates+1):'),
    ('seed=plan[\'seed\'],updates=2,','seed=plan[\'seed\'],updates=updates,'),
    ('for rep in (1,2)]','for rep in range(1,updates+1)]'),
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


namespace={**parent.closed.__globals__,'runner':runner,'__file__':__file__}
exec(compile(source(),__file__+':same_native_quality_checks_all_actual_updates','exec'),namespace)
closed=namespace['closed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')

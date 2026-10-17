"""Audit setup caching when upstream reuse leaves a generator unvisited.

Retain the pinned worker and every numerical/resource/work gate. A cached
source can have zero visits; visited sources must have exactly one retained
entry. Compiled-code caching remains bounded and must show actual reuse.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_cached_setup_pipeline as parent
except ImportError:
    import large_sft_cached_setup_pipeline as parent


def check_source_modules(proof):
    rows=proof['modules']
    assert all(row['max_entries']==1 and row['misses'] in (0,1) and row['entries']==row['misses'] for row in rows)
    assert all(row['hits']==0 for row in rows if row['misses']==0)
    assert any(row['misses']==1 for row in rows)
    code=proof['compiled_code']
    assert 0<code['entries']<=code['misses'] and code['entries']<=code['max_entries']==128 and code['hits']>0


def source():
    original=inspect.getsource(parent.readout)
    before="        assert all(row['misses']==row['entries']==row['max_entries']==1 for row in proof['modules'])"
    after='        _check_source_modules(proof)'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_scope={**vars(parent),'_check_source_modules':check_source_modules}
exec(compile(source(),__file__+':visited_source_counter_audit','exec'),_scope)
_readout=_scope['readout']


def readout(directory):
    report=_readout(directory)
    return {**report,'schema':'large_sft_cached_setup_pipeline_pilot_readout_v2',
        'audit_source':dict(path=str(Path(__file__).absolute()),sha256=parent.base.sha(__file__)),
        'unused_generators_retained_as_zero_visit_records':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();parent.base.write(args.output,readout(args.job_directory.absolute()))

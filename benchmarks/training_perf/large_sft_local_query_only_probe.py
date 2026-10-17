"""Larger DQ row groups with original M16 statistics and DK/DV schedules."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_local_query_rows_probe as parent
except ImportError:
    import large_sft_local_query_rows_probe as parent

base=parent.base


def geometry(total,index,rows):
    if index==0:return 16,((total+15)//16,32)
    return parent.geometry(total,index,rows)


def operation(*args):
    source=inspect.getsource(parent.operation)
    seams=[("schema='large_sft_local_query_rows_screen_v1'",
        "schema='large_sft_local_query_only_screen_v1',unchanged_statistics_M16_N32=True"),
        ('if rows>16 and index<2:warps=8','if rows>16 and index==1:warps=8')]
    changed=source
    for before,after in seams:
        assert changed.count(before)==1
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==source
    namespace={**vars(parent),'geometry':geometry}
    exec(compile(changed,__file__+':query_only','exec'),namespace)
    return namespace['operation'](*args)


def run(plan,output):
    function=FunctionType(parent.run.__code__,{**vars(parent),'operation':operation},'run')
    return function(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)

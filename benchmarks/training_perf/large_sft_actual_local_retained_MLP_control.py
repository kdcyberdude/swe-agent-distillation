"""Match the native group1 retained MLP graph without inner checkpoints."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_actual_local_tail_control as parent
    from . import large_sft_group1_run as native
except ImportError:
    import large_sft_actual_local_tail_control as parent
    import large_sft_group1_run as native

REPORTS=[]


@contextmanager
def binding(torch,policy,index):
    with native.mlp_binding(policy,torch,None,enabled=True) as stats:
        REPORTS.append(stats)
        yield stats


def run(plan,output):
    selected=FunctionType(parent.run.__code__,{**vars(parent),'tail_binding':binding,
        'REPORTS':REPORTS,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=parent.parent.base.read(path)
            report.update(schema='large_sft_actual_native_local_retained_MLP_control_v1',
                native_retained_MLP_graph=report.pop('native_MLP_tail_call_structure',REPORTS))
            parent.parent.base.write(path,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.base.read(args.plan),args.output)

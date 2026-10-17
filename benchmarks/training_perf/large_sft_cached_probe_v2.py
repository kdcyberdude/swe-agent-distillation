"""Fix only the retained-control probe's ambiguous reporting inverse.

Original source files and queued snapshots remain immutable. The unique
replacement retains an explicit reference-file check; no model operations,
native controls, operands, arithmetic, resource caps or tolerances change.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_fast_token_layer_probe as parent
except ImportError:
    import large_sft_fast_token_layer_probe as parent


def source():
    original=inspect.getsource(parent.run)
    before="('publish();del x,expected_y,expected_gx,expected_gp','publish()',1)"
    after="('publish();del x,expected_y,expected_gx,expected_gp','publish();assert reference_path.is_file()',1)"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_namespace={**vars(parent),'__doc__':__doc__}
exec(compile(source(),__file__+':unique_reporting_inverse','exec'),_namespace)
run=_namespace['run']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',choices=('fast','pipeline','lookahead'),required=True)
    parser.add_argument('--kind',choices=('local','global'),default='local');args=parser.parse_args()
    plan=parent.local.base.read(args.plan);original=parent.run
    parent.run=run
    try:
        if args.worker=='fast':run(plan,args.output,args.kind)
        elif args.worker=='pipeline':
            if __package__:
                from . import large_sft_pipeline_layer_probe as selected
            else:import large_sft_pipeline_layer_probe as selected
            selected.run(plan,args.output,args.kind)
        else:
            assert args.kind=='local'
            if __package__:
                from . import large_sft_local_KV_lookahead_probe as selected
            else:import large_sft_local_KV_lookahead_probe as selected
            selected.run(plan,args.output)
    finally:
        assert parent.run is run
        parent.run=original


if __name__=='__main__':main()

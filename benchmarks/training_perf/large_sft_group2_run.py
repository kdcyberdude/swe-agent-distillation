"""Exact two-layer group checkpoint experiment with CPU root boundaries."""
import argparse
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_activation_run as parent
    from . import large_sft_group2 as group2
except ImportError:
    import large_sft_activation_run as parent
    import large_sft_group2 as group2

base=parent.base


def validate_plan(plan):
    parent.parent.validate_plan({**plan,'forward_provider':'native_pack','saved_layer_selection':'global_preferred'})
    assert plan['forward_provider'] in ('fused_local_vjp','fused_local_global512')
    assert plan['group_size']==2 and plan['root_boundary_cpu'] is True and plan['head_offload_4090'] is False
    assert plan['saved_layer_selection']=='all60'
    assert plan['saved_decoders_per_group']=={str(i):2 for i in range(6)}
    assert plan['cost']['allocator_bytes']=={str(i):22*2**30 for i in range(6)}
    return plan


def render_factory(source,profile=False):
    source,seams=parent.parent.render_factory(source,profile)
    before='_evaluate_quality=load(HERE / "large_sft_quality.py", "large_sft_quality").evaluate'
    assert source.count(before)==1
    source=source.replace(before,before.replace('"large_sft_quality.py"','"large_sft_group2_quality.py"'),1)
    seams += [("        cursor = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py', 'group_cursor')\n",
               "        cursor = _group2.cursor(load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py', 'group_cursor'))\n",1),
              ('runtime.weights.cursor.index == 30','runtime.weights.cursor.index == 60',1)]
    # The activation runner's namespace already forwards _storage; reuse that
    # one explicit injected object instead of another worker global seam.
    seams=[(a.replace('_group2','_storage'),b.replace('_group2','_storage'),n) for a,b,n in seams]
    return source,seams


def make_run(plan,bridge,provider,profile=None):
    proxy=SimpleNamespace(**{**vars(parent.storage),'saved_provider':group2.saved_provider,
        'selection':lambda rank,count:tuple(range(60)),'offload_scheduler':group2.scheduler,
        'expand_transport_bound':lambda value:value,'head_binding':group2.head_binding,'cursor':group2.cursor})
    mfu=SimpleNamespace(**{**vars(parent.parent),'render_factory':render_factory})
    function=FunctionType(parent.make_run.__code__,{**vars(parent),'storage':proxy,'parent':mfu},'make_run',parent.make_run.__defaults__)
    return function(plan,bridge,provider,profile)


def rank_main(plan,output):
    retained=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    rank=int(os.environ['LOCAL_RANK'])
    class Bridge(retained.Bridge):
        configure_large=group2.configure_large
        group=group2.group
        def close(self,*,failed=False):
            super().close(failed=failed)
            path=output/f'rank{rank}.SFT600-observer.json';value=base.read(path)
            value.update(stage=plan['mode'],attention=plan['attention'],group_size=2,
                forward_provider=plan['forward_provider'],full600_stage_admitted=plan['mode']=='sustained')
            base.write(path,value)
    provider=base.load(base.HERE/('large_sft_fused_local_vjp.py' if plan['forward_provider']=='fused_local_vjp'
                                 else 'large_sft_fused_local_global512.py'),'group2_attention')
    make_run(plan,Bridge(plan,output,rank),provider)(plan,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    plan=validate_plan(base.read(args.plan))
    if args.rank:rank_main(plan,args.output)
    else:
        controller=FunctionType(base.controller.__code__,{**vars(base),
            'validate_plan':validate_plan,'ENTRY':Path(__file__).resolve()},'controller')
        controller(args.plan.absolute(),args.output)


if __name__=='__main__':main()

"""Bounded exact activation-storage experiment on natural32K large SFT."""
import argparse
import inspect
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_mfu25_run as parent
    from . import large_sft_activation_storage as storage
except ImportError:
    import large_sft_mfu25_run as parent
    import large_sft_activation_storage as storage

base = parent.base


def validate_plan(plan):
    parent.validate_plan({**plan, 'forward_provider':'native_pack'})
    assert plan['forward_provider'] in ('fused_local_vjp','fused_local_global512')
    assert plan['root_boundary_cpu'] is True and plan['mlp_down_vjp_only'] is True
    assert plan['head_offload_4090'] is True
    assert plan['saved_decoders_per_group'] == {'0':4,'1':4,'2':3,'3':3,'4':3,'5':4}
    assert plan['cost']['allocator_bytes'] == {str(i):(28 if i in (0,1,5) else 22)*2**30 for i in range(6)}
    return plan


def write_extension(output, rank, stats, saved_stats):
    assert stats['restored'] and stats['K_hits'] > 0 and stats['V_hits'] > 0 and not stats['missed_tiles']
    assert saved_stats['restored'] and saved_stats['saved_tail_entries'] == len(saved_stats['layers'])
    base.write(output/f'rank{rank}.native_reuse_extension.json', dict(qkv=stats,
        saved_group_layer=saved_stats, root_boundaries='pinned_cpu_exact_BF16',
        independent_native_projection_VJPs_unchanged=True))


def write_mlp(output, rank, stats):
    assert stats['restored'] and stats['cache_disabled']
    base.write(output/f'rank{rank}.mlp-replay.json', stats)


def make_run(plan, bridge, provider, profile=None):
    assert profile is None
    rank = int(os.environ['LOCAL_RANK'])
    saved = storage.saved_provider(storage.selection(rank, plan['saved_decoders_per_group'][str(rank)]))
    source, seams = parent.render_factory(inspect.getsource(base.make_rank_run), False)
    before = parent.cached.TAIL_AFTER
    after = before.replace('as _tail_stats, scheduler.scope',
        'as _tail_stats, _mlp_replay(policy, torch, runtime.weights, enabled=True) as _mlp_stats, scheduler.scope')
    seams += [(before, after, 1),
        (parent.cached.QV_AFTER, parent.cached.QV_AFTER.replace('with _qv_reuse',
            'with _storage.head_binding(policy, torch, ids, rank=rank) as _head_inputs, _qv_reuse'), 1),
        ('            states = policy.text_model(input_ids=ids.unsqueeze(0), attention_mask=masks, use_cache=False).last_hidden_state[0]\n',
         "            states = policy.text_model(**_storage.model_inputs(_head_inputs), attention_mask=masks, use_cache=False).last_hidden_state[0]\n", 1),
        ("        scheduler = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd')\n",
         "        scheduler = _storage.offload_scheduler(load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd'))\n", 1),
        ("        transport = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py', 'group_transport')\n",
         "        transport = _storage.expand_transport_bound(load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py', 'group_transport'))\n", 1),
        ("        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n",
         "        _write_mlp(output,rank,_mlp_stats)\n        write(output/f'rank{rank}.head-storage.json',_head_inputs['stats'])\n        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n", 1)]
    before = '                _saved_tail_forward=_saved_tail_forward)\n'
    assert source.count(before) == 1
    source = source.replace(before,
        '                _saved_tail_forward=_saved_tail_forward, _mlp_replay=_mlp_replay, _write_mlp=_write_mlp, _storage=_storage)\n', 1)
    namespace = {**vars(base), '_optimization_seams':seams,
        '_projection_reuse':parent.optimized.reuse.binding,
        '_optimized_norm_storage':parent.native_norms if plan['norm_native_reductions'] else parent.optimized.norms,
        '_write_optimization':parent.optimized.write_optimization,
        '_qv_reuse':parent.parent.parent.qkv.binding,
        '_tail_checkpoint':saved.binding, '_saved_tail_forward':saved.grouped_forward,
        '_write_extension':write_extension, '_mlp_replay':storage.mlp_binding,
        '_write_mlp':write_mlp, '_storage':storage}
    exec(compile(source, __file__+':factory', 'exec'),namespace)
    return namespace['make_rank_run'](plan,bridge,provider)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args=parser.parse_args()
    plan=validate_plan(base.read(args.plan))
    if args.rank:
        function=FunctionType(parent.rank_main.__code__,{**vars(parent), 'make_run':make_run,
            'PROVIDERS':{'fused_local_vjp':'large_sft_fused_local_vjp.py',
                         'fused_local_global512':'large_sft_fused_local_global512.py'}},'rank_main')
        function(plan,args.output)
    else:
        function=FunctionType(base.controller.__code__,{**vars(base),
            'validate_plan':validate_plan,'ENTRY':Path(__file__).resolve()},'controller')
        function(args.plan.absolute(),args.output)


if __name__ == '__main__':
    main()

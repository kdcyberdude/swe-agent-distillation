"""Fresh matched Adam-step-three control and optimized continuation updates.

Both arms use identical pinned sources, native-pack attention, checkpoint,
weighted objective, RNG and held-out scorer. Existing continuation gates apply.
"""
import argparse
import ast
import inspect
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_continuation as original
    from . import large_sft_optimized as optimized
    from . import large_sft_qkv_tail as qkv_tail
    from . import large_sft_projection_capture as projection_capture
    from . import large_sft_qkv_global as qkv_global
except ImportError:
    import large_sft_continuation as original
    import large_sft_optimized as optimized
    import large_sft_qkv_tail as qkv_tail
    import large_sft_projection_capture as projection_capture
    import large_sft_qkv_global as qkv_global


def validate_plan(plan):
    original.validate_plan(plan)
    assert plan['attention'] == 'native_pack'
    assert plan['optimization'] in ('control', 'mlp_reuse', 'mlp_reuse_norm_vjp')
    return plan


def render_run(source, optimization):
    if optimization == 'control':
        return source
    seams = [(optimized.REUSE_BEFORE, optimized.REUSE_AFTER),
             ('        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n',
              '        _write_optimization(output, rank, plan, _reuse_stats)\n        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n')]
    if optimization == 'mlp_reuse_norm_vjp':
        seams.append((optimized.NORM_BEFORE, optimized.NORM_AFTER))
    for before, after in seams:
        source = original.diagnostic.replace_once(source, before, after)
    ast.parse(source)
    return source


def render_qkv_tail(source):
    helpers = qkv_tail.parent
    seams = [(helpers.QV_BEFORE, helpers.QV_AFTER), (helpers.TAIL_BEFORE, helpers.TAIL_AFTER),
             (helpers.EXPORT_BEFORE, helpers.EXPORT_AFTER),
             ("        grouped_forward = grouped_namespace['forward']\n",
              "        grouped_forward = _saved_tail_forward(grouped_namespace['forward'])\n")]
    for before, after in seams:
        source = original.diagnostic.replace_once(source, before, after)
    ast.parse(source)
    return source


def rank_main(plan, output):
    def private(source, namespace, name, filename):
        if name == 'run':
            source = render_run(source, plan['optimization'])
            namespace = {**namespace, '_projection_reuse': optimized.reuse.binding,
                         '_optimized_norm_storage': optimized.norms,
                         '_write_optimization': optimized.write_optimization}
            if plan.get('full_k_reuse') and plan['optimization'] != 'control':
                source = render_qkv_tail(source)
                namespace.update(_qv_reuse=qkv_tail.qkv.binding,
                    _tail_checkpoint=qkv_tail.parent.tail.binding,
                    _saved_tail_forward=qkv_tail.parent.tail.grouped_forward,
                    _write_extension=qkv_tail.write_extension)
                if plan.get('saved_layer_selection') == 'global_preferred':
                    namespace.update(_tail_checkpoint=qkv_global.saved.binding,
                        _saved_tail_forward=qkv_global.saved.grouped_forward,
                        _write_extension=qkv_global.write_extension)
                if plan.get('capture_projection_inputs'):
                    def capture(*args, **kwargs):
                        return projection_capture.binding(*args, **kwargs, output=output,
                            rank=int(os.environ['LOCAL_RANK']))
                    namespace['_qv_reuse'] = capture
        return original.diagnostic.private_function(source, namespace, name, filename)
    diagnostic = SimpleNamespace(**{**vars(original.diagnostic), 'private_function': private})
    function = FunctionType(original.rank_main.__code__,
        {**original.__dict__, 'diagnostic': diagnostic}, 'rank_main')
    function(plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(original.base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        function = original.diagnostic.private_function(
            original.render_controller(inspect.getsource(original.base.controller)),
            {**original.base.__dict__, 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()},
            'controller', str(__file__) + ':controller')
        function(args.plan.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()

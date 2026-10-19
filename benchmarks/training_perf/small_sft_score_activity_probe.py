"""Bracket the complete unchanged-size VJP with one fused row-activity prepass.

Retained represented inputs, all products, native-difference limits and original
seven event/wall samples remain. Full FP32 gates precede any model promotion.
"""
import inspect

import small_sft_gradient_layout_probe as parent
from small_sft_score_activity import replace


def rewrite(source):
    before = "    report = dict(scope="
    start = source.index(before)
    end = source.index('\n                  GPU_UUID=',start)
    return replace(source, [
        ('    import small_sft_gradient_layout as candidate',
         '    import small_sft_gradient_layout as candidate\n    import small_sft_score_activity as activity'),
        ('    if args.pack64 and args.aligned:', '    if args.pack64 or args.aligned:'),
        ('    changed = candidate.build(torch, column_output=not args.pack64, aligned_output=args.aligned,\n'
         '                              pack_depth=64 if args.pack64 else 32)',
         '    changed = activity.build(torch)'),
        ('''    if args.pack64:
        assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    else:
        assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column''',
         "    assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code"),
        ("column-vjp.py", "activity-vjp.py"),
        (source[start:end], '    report = dict(scope=__doc__,'),
        ("('pack64' if args.pack64 else 'column',changed)", "('activity',changed)"),
    ])


if __name__ == '__main__':
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()

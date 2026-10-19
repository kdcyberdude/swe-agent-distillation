"""Match disjoint operand addresses in selective-add candidate and controls."""
from pathlib import Path
from small_sft_native_add_cost_probe import rewrite


if __name__=='__main__':
    source = rewrite(Path(__file__).with_name('small_sft_compressed_pool_add_probe.py').read_text())
    edits = [
        ('    native = [t.cuda() for t in host]',
         '    native = [t.cuda() for t in host]\n    right = [t.cuda() for t in host]'),
        ('    pairs = dict(dense=(0,0), sparse=(1,1), mixed=(0,1))',
         '    assert all(a.data_ptr()!=b.data_ptr() for a in (*native,*compressed) for b in right)\n'
         '    pairs = dict(dense=(0,0), sparse=(1,1), mixed=(0,1))'),
        ('torch.add(native[a],native[b]).view(torch.uint8).cpu()',
         'torch.add(native[a],right[b]).view(torch.uint8).cpu()'),
        ('        operands = native', '        operands = right'),
        ('    del left, operands, compressed, native, pool',
         '    del left, operands, compressed, native, right, pool'),
        ('                  placement=args.placement, selector_counters=selector.stats(selected),',
         '                  placement=args.placement, selector_counters=selector.stats(selected),\n'
         '                  disjoint_operand_copies=True,'),
        ('Inputs are native or left-only compressed according to placement;',
         'Controls and candidate both use disjoint physical operand copies. Inputs are native or left-only compressed according to placement;'),
    ]
    changed = source
    for before,after in edits:
        assert changed.count(before)==1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):
        assert inverse.count(after)==1
        inverse = inverse.replace(after,before,1)
    assert inverse==source
    exec(compile(changed,__file__+':probe','exec'))

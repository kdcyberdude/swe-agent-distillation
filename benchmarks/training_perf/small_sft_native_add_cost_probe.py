"""Retained hidden-size additions with selective output allocation and carry input."""
from pathlib import Path


def rewrite(original):
    edits = [
        ('import small_sft_compressed_pool as backend',
         'import small_sft_compressed_pool as backend\nimport small_sft_native_add_pool as selector'),
        ("    parser.add_argument('--output', type=Path, required=True)",
         "    parser.add_argument('--selector-library', type=Path, required=True)\n"
         "    parser.add_argument('--placement', choices=('native-inputs','left-compressed'), required=True)\n"
         "    parser.add_argument('--output', type=Path, required=True)"),
        ('    handle = backend.library(args.library)',
         '    selected = selector.library(args.selector_library)\n'
         '    assert selector.stats(selected)==[0]*8\n'
         '    handle = backend.library(args.library)'),
        ("        operands = compressed if label=='compressed' else native",
         "        operands = native\n"
         "        left = compressed if label=='compressed' and args.placement=='left-compressed' else native"),
        ('result = torch.add(operands[a], operands[b])',
         'result = torch.add(left[a], operands[b])'),
        ("                    with torch.cuda.use_mem_pool(pool):\n                        return execute()",
         '                    assert selected.native_add_pool_enable(host[0].numel(),0,*pool.id)==0\n'
         '                    try:\n                        return execute()\n'
         '                    finally:\n'
         '                        assert selected.native_add_observer_disable()==0\n'
         '                        counts = selector.stats(selected)\n'
         '                        assert counts[3]==counts[4]==16 and counts[5]==counts[7]==0, counts'),
        ('    del operands, compressed, native, pool', '    del left, operands, compressed, native, pool'),
        ('                  library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),',
         '                  library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),\n'
         '                  selector_library_sha256=hashlib.sha256(args.selector_library.read_bytes()).hexdigest(),\n'
         '                  placement=args.placement, selector_counters=selector.stats(selected),'),
        ('Compressed inputs and outputs give a component screen; graph coverage, mixed native/pool inputs, RMS, model synchronization and memory pressure are excluded.',
         'Only candidate output allocations use native callbacks. Inputs are native or left-only compressed according to placement; callback activation/removal/checks are inside each16-add timing bracket. Actual carry frequency, other-operation observer overhead, RMS, model synchronization and model memory pressure are excluded.'),
    ]
    changed = original
    for before,after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact original retained native-add bracket required')
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):
        if inverse.count(after)!=1:
            raise ValueError('Selective addition source inverse is ambiguous')
        inverse = inverse.replace(after,before,1)
    assert inverse==original
    return changed


if __name__=='__main__':
    path = Path(__file__).with_name('small_sft_compressed_pool_add_probe.py')
    exec(compile(rewrite(path.read_text()), __file__+':probe', 'exec'))

"""Allocation-only lossless compression screen using independent full VJPs."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import small_sft_compressible as storage
import small_sft_gradient_layout_probe as parent


def rewrite(source):
    edits = [
        ("    if args.pack64 and args.aligned:\n        raise ValueError('Packing and output-layout screens must remain separate')",
         "    if args.pack64 or args.aligned:\n        raise ValueError('Memory compression must remain separate from geometry changes')"),
        ('''    changed = candidate.build(torch, column_output=not args.pack64, aligned_output=args.aligned,
                              pack_depth=64 if args.pack64 else 32)''',
         '    changed = candidate.build(torch,column_output=False,arena=_arena)'),
        ('''    if args.pack64:
        assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    else:
        assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column''',
         '''    assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    assert changed.proof['compressible_memory'] and not current.proof['compressible_memory']'''),
        ("'column-vjp.py'", "'compressed-vjp.py'"),
        ("'pack64' if args.pack64 else 'column'", "'compressed'"),
        ('current=current.proof, candidate=changed.proof, independent_implementations=True, global_registry_unchanged=True, cases={}',
         'current=current.proof, candidate=changed.proof, independent_implementations=True, global_registry_unchanged=True, extension_sha256=_extension_sha256, cases={}'),
        ('report.update(seconds=time.monotonic()-started, allocator=torch.cuda.memory_stats())',
         'report.update(seconds=time.monotonic()-started, allocator=torch.cuda.memory_stats(), compressed_allocator=_arena.extension.stats())'),
        ("assert all(allocation[n] <= 12*2**30 for n in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))",
         "assert all(allocation[n]+_arena.extension.stats()['peak_bytes'] <= 12*2**30 for n in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))"),
    ]
    changed = source
    for before,after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact independent VJP screen required')
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):
        inverse = inverse.replace(after,before,1)
    if inverse!=source:
        raise ValueError('Compressible screen source inverse failed')
    return changed


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--extension',type=Path,required=True)
    args,remaining = parser.parse_known_args()
    extension = storage.load(args.extension)
    assert extension.stats()['live_allocations']==0
    arena = storage.Arena(extension)
    source = rewrite(inspect.getsource(parent.main))
    scope = {**vars(parent),'_arena':arena,
             '_extension_sha256':hashlib.sha256(args.extension.read_bytes()).hexdigest(),'__doc__':__doc__}
    original_argv = sys.argv
    sys.argv = [sys.argv[0],*remaining]
    try:
        exec(compile(source,__file__+':screen','exec'),scope)
        scope['main']()
    finally:
        cleanup_start = time.monotonic()
        arena.close()
        cleanup_seconds = time.monotonic()-cleanup_start
        sys.argv = original_argv
    final = dict(extension.stats())
    assert final['live_bytes']==final['live_allocations']==final['cleanup_errors']==0
    output = Path(remaining[remaining.index('--output')+1])
    result = json.loads((output/'result.json').read_text())
    result.update(compressed_allocator_after_close=final,cleanup_seconds=cleanup_seconds,
        scope='Allocation-only full-VJP native-difference/timing screen. Only P/dS scratch and dK/dV FP32 buffers use verified generic-compression allocations; all original matrix instructions/stores/dtypes/geometry and per-head BF16 output casts remain. Arena allocation occurs before candidate timing samples; synchronized last-view cleanup occurs after all timing samples. Combined Torch reserved peak plus external physical handle peak stays within original12GiB operation limit. No full-SFT, quality, sustained or MFU claim.')
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()

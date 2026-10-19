"""Retained-input complete-VJP bracket for one larger receiver head batch."""
from pathlib import Path


if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_gradient_layout_probe.py').read_text()
    before = '''    current = candidate.build(torch, column_output=False)
    original_accumulate = current.vjp.__globals__['_accumulate']
    changed = candidate.build(torch, column_output=not args.pack64, aligned_output=args.aligned,
                              pack_depth=64 if args.pack64 else 32)
    assert current.vjp.__globals__['_accumulate'] is original_accumulate
    if args.pack64:
        assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    else:
        assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column
'''
    after = '''    assert torch.cuda.get_device_capability()[0]==12
    extension = storage.load(args.extension)
    assert extension.stats()['live_allocations']==0
    control_arena, changed_arena = storage.Arena(extension), storage.Arena(extension)
    current = candidate.build(torch,column_output=False,arena=control_arena)
    changed = receiver.build(torch,column_output=False,arena=changed_arena)
    assert current.proof['group_heads']==1 and changed.proof['group_heads']==4
    assert current.source==changed.source
    assert current.proof['score_source_sha256']==changed.proof['score_source_sha256']
    assert current.vjp.__globals__['_accumulate'].__code__.co_code==changed.vjp.__globals__['_accumulate'].__code__.co_code
'''
    finish = '''    control_arena.close();changed_arena.close()
    import gc
    gc.collect()
    torch.cuda.synchronize()
    physical = extension.stats()
    assert physical['live_allocations']==physical['live_bytes']==physical['cleanup_errors']==0
    assert physical['verified_compressed_allocations']==6
    assert allocation['reserved_bytes.all.peak']+physical['peak_bytes']<=12*2**30
    report.update(passed=True,external_after_close=physical,
        extension_sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        scope='Receiver head4 versus head1 only; unchanged query2048/score/FP32 accumulation/per-head BF16 casts/full4gradient products and compressed arenas. Retained representative input complete-VJP native-difference/finite and isolated event/wall brackets; no FP32 oracle, model, quality or MFU qualification. A material gain requires original higher-precision gates before model integration.')
    (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n')
'''
    edits = [
        ("    parser.add_argument('--aligned', action='store_true')\n    parser.add_argument('--pack64', action='store_true')",
         "    parser.add_argument('--extension',type=Path,required=True)"),
        ("    if args.pack64 and args.aligned:\n        raise ValueError('Packing and output-layout screens must remain separate')\n",
         '    # One fixed receiver batch comparison; no geometry sweep.\n'),
        ('    import small_sft_gradient_layout as candidate',
         '    import small_sft_gradient_layout as candidate\n    import small_sft_receiver_heads as receiver\n    import small_sft_compressible as storage'),
        ('12*2**30/torch.cuda.get_device_properties','10*2**30/torch.cuda.get_device_properties'),
        (before,after),
        ("'pack64' if args.pack64 else 'column'","'receiver_head4'"),
        ("'column-vjp.py'","'receiver-head4-vjp.py'"),
    ]
    final = '''    allocation = report['allocator']
    assert allocation['num_alloc_retries'] == allocation['num_ooms'] == 0
    assert all(allocation[n] <= 12*2**30 for n in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
    assert all(OPDEF_TO_LIB[n] is value for n,value in registered.items()) and OPDEF_TO_LIB.keys() == registered.keys()
'''
    edits.append((final,final+finish))
    source = original
    for before,after in edits:
        assert source.count(before)==1,before[:100]
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==original
    exec(compile(source,__file__+':component','exec'))

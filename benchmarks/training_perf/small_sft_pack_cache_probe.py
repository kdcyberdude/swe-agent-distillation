"""Reuse the retained full-VJP bracket for one cache-hint-only comparison."""
import json
from pathlib import Path
import sys

import small_sft_pack_cache as provider
import small_sft_score_attention as score


POLICY = 'stream_outputs_KV_cg'


def source():
    # CPU source admission precedes every Torch/CUDA import in the parent probe.
    changed=provider.rewrite(score.SOURCE,policy=POLICY)
    assert changed.count('cache_modifier=".cs"')==2
    assert changed.count('cache_modifier=".cg"')==2
    original=Path(__file__).with_name('small_sft_gradient_layout_probe.py').read_text()
    edits=[
        ('import small_sft_gradient_layout as candidate','import small_sft_pack_cache as candidate'),
        ("    parser.add_argument('--aligned', action='store_true')\n",''),
        ("    parser.add_argument('--pack64', action='store_true')\n",''),
        ("    if args.pack64 and args.aligned:\n        raise ValueError('Packing and output-layout screens must remain separate')\n",''),
        ('current = candidate.build(torch, column_output=False)',"current = candidate.build(torch, policy='native')"),
        ('''changed = candidate.build(torch, column_output=not args.pack64, aligned_output=args.aligned,
                              pack_depth=64 if args.pack64 else 32)''',
         f"changed = candidate.build(torch, policy={POLICY!r})"),
        ('''    if args.pack64:
        assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    else:
        assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column''',
         "    assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code"),
        ("'column-vjp.py'","'cache-vjp.py'"),
        ("'pack64' if args.pack64 else 'column'",repr(POLICY)),
        ('Direct current/candidate full-VJP timing and native difference only.',
         'Cache-hint-only full-VJP timing and full native byte equality.'),
        ('selected output layout or packing contraction','streaming P/dS output store policy'),
        ('        del actual, x, z, error',
         "        assert all(row['byte_equal'] for row in differences.values())\n        del actual, x, z, error"),
    ]
    result=original
    for before,after in edits:
        assert result.count(before)==1,before
        result=result.replace(before,after,1)
    # Empty replacement removals cannot be inverted by a plain str.replace.
    assert result.count('policy=')==2 and 'args.pack64' not in result and 'args.aligned' not in result
    compile(result,__file__+':probe','exec')
    return result


if __name__=='__main__':
    exec(compile(source(),__file__+':probe','exec'),dict(__name__='__main__',__file__=__file__))
    output=Path(sys.argv[sys.argv.index('--output')+1])
    assert len(provider.INSTANCES)==2
    kernel=provider.INSTANCES[1].vjp.__globals__['kernel']()
    artifacts=[]
    for device_cache in kernel.device_caches.values():
        for compiled in device_cache[0].values():
            ptx=compiled.asm['ptx']
            assert 'st.global.cs' in ptx
            assert 'ld.global.cg' in ptx or 'cp.async.cg.shared.global' in ptx
            path=output/f'stream-output-kernel{len(artifacts)}.ptx'
            path.write_text(ptx);artifacts.append(path.name)
    assert artifacts
    report=json.loads((output/'result.json').read_text())
    report['compiled_stream_store_kernels']=artifacts
    control=min(report['cases'][key]['median_wall_seconds'] for key in ('control_before','control_after'))
    gain=control-report['cases'][POLICY]['median_wall_seconds']
    report['conditional_seven_global_VJP_saving_seconds']=7*gain
    report['eligible']=7*gain>=.037289
    report['scope']+=' Cache-hint-only edit; no arithmetic change or new whole-model/MFU/quality claim. Emitted PTX streaming stores checked.'
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')

"""Reuse the full retained-input VJP bracket for one larger packing row tile."""
import json
from pathlib import Path
import sys

import small_sft_pack_cache_probe as bracket
import small_sft_pack_rows as provider


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    prior=root/'benchmarks/results/training_perf/small_sft70_20261016/pack-stream-stores-sm89-GPU-v1/current-vjp.py'
    provider.geometry(prior.read_text())  # Exact CPU host-source inverse before CUDA.
    source=bracket.source()
    edits=[('import small_sft_pack_cache as candidate','import small_sft_pack_rows as candidate'),
        ("'stream_outputs_KV_cg'","'rows128'"),
        ("'cache-vjp.py'","'rows-vjp.py'"),
        ('Cache-hint-only full-VJP timing and full native byte equality.',
         'Packing-row tile128/warps8 full-VJP timing and full native byte equality.'),
        ('streaming P/dS output store policy','packing query-row tile and warp count')]
    for before,after in edits:
        expected=2 if before=="'stream_outputs_KV_cg'" else 1
        assert source.count(before)==expected,before
        source=source.replace(before,after)
    exec(compile(source,__file__+':probe','exec'),dict(__name__='__main__',__file__=__file__))
    output=Path(sys.argv[sys.argv.index('--output')+1])
    assert len(provider.INSTANCES)==2
    assert provider.INSTANCES[0].proof['score_source_sha256']==provider.INSTANCES[1].proof['score_source_sha256']
    report=json.loads((output/'result.json').read_text())
    controls=min(report['cases'][n]['median_wall_seconds'] for n in ('control_before','control_after'))
    gain=7*(controls-report['cases']['rows128']['median_wall_seconds'])
    resources=[]
    for cache in provider.INSTANCES[1].vjp.__globals__['kernel']().device_caches.values():
        for compiled in cache[0].values():
            resources.append(dict(registers=compiled.n_regs,spills=compiled.n_spills,shared_bytes=compiled.metadata.shared))
    assert resources
    report.update(conditional_seven_global_VJP_saving_seconds=gain,eligible=gain>=.037289,
        candidate_resources=resources,scope=report['scope']+' Unchanged score kernel source/all full gradient products, different BM and warp mapping. All native bytes required; padding/replayed QK earns no extra useful work. No model/MFU/quality claim.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')

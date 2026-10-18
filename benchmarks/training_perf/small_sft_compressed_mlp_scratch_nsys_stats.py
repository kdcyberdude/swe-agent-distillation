"""Compressed MLP scratch integrity, unchanged vendor reports and geometry-resolved costs."""
import inspect
import json
from pathlib import Path
import sys

import small_sft_async_peer_forward_nsys_summary as summary
import small_sft_unscoped_kernel_cost as geometry


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    import hashlib
    manifest = json.loads((artifacts/'compressed_MLP_scratch_nsys_inputs_v1.json').read_text())
    for name,expected in manifest['files'].items():
        digest = hashlib.sha256()
        with Path(name).open('rb') as handle:
            while block := handle.read(2**20):digest.update(block)
        assert digest.hexdigest()==expected,name
    path = Path(__file__).with_name('small_sft_async_peer_forward_nsys_stats.py')
    source = path.read_text()
    before = 'async_peer_forward_nsys_integrity_close_v1.py'
    assert source.count(before) == 1
    source = source.replace(before,'compressed_MLP_scratch_nsys_integrity_close_v1.py',1)
    scope = dict(__name__='__main__',__file__=str(path))
    exec(compile(source,__file__+':stats','exec'),scope)
    output = scope['args'].output
    summary_path = artifacts/'compressed_MLP_scratch_nsys_summary_v1.json'
    geometry_path = artifacts/'compressed_MLP_scratch_kernel_geometry_v1.json'
    previous = sys.argv
    try:
        sys.argv = [previous[0],'--stats',str(output),'--output',str(summary_path)]
        summary.main()
        source = inspect.getsource(geometry.main)
        before = 'Rejected forward-only service candidate, not current-best timing.'
        assert source.count(before) == 1
        source = source.replace(before,'Compressed MLP scratch compressed/selective recipe diagnostic timing.',1)
        scope = dict(vars(geometry))
        exec(compile(source,__file__+':geometry','exec'),scope)
        sys.argv = [previous[0],'--summary',str(summary_path),
                    '--trace',str(output/'report_cuda_gpu_trace_nvtx-name.csv'),
                    '--output',str(geometry_path)]
        scope['main']()
    finally:
        sys.argv = previous
    assert all(json.loads(p.read_text())['passed'] for p in
               (artifacts/'compressed_MLP_scratch_nsys_integrity_closed_v1.json',summary_path,geometry_path))
    (output/'analysis.json').write_text(json.dumps(dict(passed=True,
        summary=str(summary_path),geometry=str(geometry_path),
        scope='Compressed MLP scratch diagnostic only. Original vendor projection/launch attribution and all activity totals/unions reproduced. No cross-device clock/critical-path gain, model speed, quality or MFU claim.'),indent=2)+'\n')

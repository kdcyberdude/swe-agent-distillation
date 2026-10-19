"""Unchanged backward-only training with bounded local allocator-boundary observations."""
import json
import os
from pathlib import Path
import sys

path = Path(__file__).with_name('small_sft_head_pair_model_run.py')
source = path.read_text()
before,after = 'import small_sft_head_pair_model as peer_model','import small_sft_head_pair_allocator_trace as peer_model'
assert source.count(before) == 1
source = source.replace(before,after,1)
try:
    exec(compile(source,__file__+':allocator-trace','exec'),globals())
finally:
    if __name__ == '__main__' and os.environ.get('LOCAL_RANK') == '0':
        output = Path(sys.argv[sys.argv.index('--output')+1])
        report = output/'result.json'
        if report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; includes bounded attention allocator-boundary counters'
            report.write_text(json.dumps(result,indent=2)+'\n')

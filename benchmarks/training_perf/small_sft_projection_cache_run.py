"""Current recipe with supported-row roots plus frozen projector replay caching."""
from pathlib import Path
import json
import os
import sys


path = Path(__file__).with_name('small_sft_late_outputs_run.py')
source = path.read_text()
before = '''    after = "'../small_sft_late_outputs_cache.py'"'''
after = '''    after = "'../small_sft_projection_cache.py'"'''
assert source.count(before) == 1
source = source.replace(before, after, 1)
try:
    exec(compile(source, __file__+':projection-worker', 'exec'), globals())
finally:
    if __name__ == '__main__':
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK', '0')}.residual-rms.json").write_text(
            json.dumps(namespace.get('_residual_state'), indent=2)+'\n')

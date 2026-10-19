"""Original two-target resource gate for one shared M32/native-PV combination."""
import argparse
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import small_sft_gluon_query_cpu as parent


def offline(output):
    source = inspect.getsource(parent.offline)
    edits = [
        ("    if shared_query:\n        import small_sft_gluon_shared_query as candidate\n    else:\n        import small_sft_gluon_query as candidate",
         '    import small_sft_gluon_shared_native_pv as candidate\n    shared_query = True'),
        ("            assert before_loop.count('tt.load')==4",
         "            assert before_loop.count('tt.load')==4\n            assert ir.count('tt.dot')==8\n            assert ir.count('scf.for')==1\n            assert 'warpsPerCTA = [2, 4]' in ir and 'warpsPerCTA = [1, 8]' in ir"),
        ("query_storage='shared' if shared_query else 'register_operands'",
         "query_storage='shared_M32_native_PV'"),
        ('One M32N64W8 explicit-layout candidate', 'One shared M32N64W8 native QK2x4/PV1x8 candidate'),
    ]
    for before, after in edits:
        if source.count(before)!=1:
            raise ValueError('Exact original shared-query resource proof required')
        source = source.replace(before, after, 1)
    scope = {**vars(parent), '__file__':__file__}
    exec(compile(source, __file__+':offline', 'exec'), scope)
    scope['offline'](output)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.output.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('150s CPU bound')))
    signal.alarm(150)
    if args.offline:
        offline(args.output)
    else:
        folder = Path(__file__).resolve().parent
        commands = [
            ['/home/kd/.local/bin/uv', 'run', '--no-project', '--python', sys.executable, '--with', 'pytest',
             'python', '-m', 'pytest', '-q', str(folder/'test_small_sft_gluon_shared_native_pv.py'),
             '--junitxml', str(args.output/'pytest.xml'), '-o', 'cache_dir='+str(args.output/'pytest-cache')],
            [sys.executable, __file__, '--offline', '--output', str(args.output/'offline')],
        ]
        rows = []
        for index, command in enumerate(commands):
            result = subprocess.run(command, capture_output=True, text=True, timeout=140)
            (args.output/f'command{index}.stdout').write_text(result.stdout)
            (args.output/f'command{index}.stderr').write_text(result.stderr)
            rows.append(dict(command=command, exit_code=result.returncode))
            assert result.returncode==0, result.stderr[-3000:]+result.stdout[-3000:]
        (args.output/'result.json').write_text(json.dumps(dict(passed=True, commands=rows), indent=2)+'\n')

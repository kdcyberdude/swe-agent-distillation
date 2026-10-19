"""Bounded native-geometry compile proof using the unchanged target compiler gate."""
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
        ('import small_sft_gluon_shared_query as candidate','import small_sft_gluon_native_query as candidate'),
        ('len(mma)==128','len(mma)==256'),
        ("before_loop.count('tt.load')==4","before_loop.count('tt.load')==8"),
        ("before_loop.count('ttg.local_alloc')==4","before_loop.count('ttg.local_alloc')==8"),
        ('MMA_per_query_row_and_key_tile=len(mma)/32','MMA_per_query_row_and_key_tile=len(mma)/64'),
        ('One M32N64W8 explicit-layout candidate','One native M64N64W8 explicit-layout candidate'),
        ('Four Q fragments loaded before key loop','Eight shared Q64 fragments loaded before key loop'),
    ]
    for before,after in edits:
        if source.count(before)!=1:raise ValueError('Exact existing two-target resource gate required')
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__file__':__file__}
    exec(compile(source,__file__+':offline','exec'),scope)
    scope['offline'](output,shared_query=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('150s CPU bound')))
    signal.alarm(150)
    if args.offline:
        offline(args.output)
    else:
        folder = Path(__file__).resolve().parent
        commands = [[
            '/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',
            str(folder/'test_small_sft_gluon_native_query.py'),'--junitxml',str(args.output/'pytest.xml'),
            '-o','cache_dir='+str(args.output/'pytest-cache')],
            [sys.executable,__file__,'--offline','--output',str(args.output/'offline')]]
        rows = []
        for index,command in enumerate(commands):
            result = subprocess.run(command,capture_output=True,text=True,timeout=140)
            (args.output/f'command{index}.stdout').write_text(result.stdout)
            (args.output/f'command{index}.stderr').write_text(result.stderr)
            rows.append(dict(command=command,exit_code=result.returncode))
            assert result.returncode==0,result.stderr[-3000:]+result.stdout[-3000:]
        (args.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')

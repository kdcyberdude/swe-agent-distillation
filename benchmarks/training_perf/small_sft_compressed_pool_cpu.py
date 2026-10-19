"""Build/import, native guard regression and complete probe CLI without CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    folder = Path(__file__).resolve().parent
    commands = [
        [sys.executable,str(folder/'small_sft_compressed_pool.py'),
         '--output',str(args.output/'build')],
        ['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,
         '--with','pytest','python','-m','pytest','-q',
         str(folder/'test_small_sft_compressed_pool.py'),
         '--junitxml',str(args.output/'pytest.xml'),
         '-o','cache_dir='+str(args.output/'pytest-cache')],
        [sys.executable,str(folder/'small_sft_compressed_pool_probe.py'),'--help'],
    ]
    environment = {**os.environ,'CUDA_VISIBLE_DEVICES':'',
                   'SMALL_SFT_COMPRESSED_POOL_LIBRARY':str(args.output/'build/compressed_pool.so')}
    rows = []
    for index,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=60,
                                cwd=root,env=environment)
        (args.output/f'command{index}.stdout').write_text(result.stdout)
        (args.output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        assert result.returncode==0,result.stderr[-3000:]+result.stdout[-3000:]
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')

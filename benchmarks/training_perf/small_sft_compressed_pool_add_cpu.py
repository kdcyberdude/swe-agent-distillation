"""Check both bounded native-add cost probe entry points without CUDA."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    commands = []
    for name in ('small_sft_compressed_pool_add_probe.py', 'small_sft_compressed_pool_add_run.py'):
        path = Path(__file__).with_name(name)
        ast.parse(path.read_text())
        result = subprocess.run([sys.executable, str(path), '--help'], capture_output=True,
                                text=True, timeout=15, env={**os.environ, 'CUDA_VISIBLE_DEVICES':''})
        (args.output/(name+'.stdout')).write_text(result.stdout)
        (args.output/(name+'.stderr')).write_text(result.stderr)
        assert result.returncode==0, result.stderr
        commands.append(dict(source=str(path), exit_code=result.returncode))
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, commands=commands), indent=2)+'\n')

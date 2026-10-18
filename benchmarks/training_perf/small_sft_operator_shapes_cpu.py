"""Bounded annotation regressions and two CLI smokes without CUDA initialization."""
import argparse
import json
import os
from pathlib import Path
import subprocess


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    commands = [[
        '/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
        '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_operator_shapes.py'),
        '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')]]
    for name in ('small_sft_operator_shapes_profile.py','small_sft_operator_shapes_nsys.py'):
        code = "import runpy,sys,torch;sys.argv="+repr([name,'--output',str(output/'cli'),'--compressible-extension',str(root/'benchmarks/results/training_perf/small_sft70_20261016/compressible-build-v1/small_sft_compressible_ext.cpython-312-x86_64-linux-gnu.so'),'--help'])+"\ntry:runpy.run_path("+repr(str(root/'benchmarks/training_perf'/name))+",run_name='__main__')\nexcept SystemExit as error:assert error.code==0\nassert not torch.cuda.is_initialized()\nprint('CUDA_UNINITIALIZED')\n"
        commands.append([str(root/'benchmarks/.venv/bin/python'),'-c',code])
    rows = []
    env = dict(os.environ,PYTHONPATH=str(root/'benchmarks/training_perf')+os.pathsep+str(root))
    for index,command in enumerate(commands):
        result = subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=root,env=env)
        (output/f'command{index}.stdout').write_text(result.stdout)
        (output/f'command{index}.stderr').write_text(result.stderr)
        rows.append(dict(command=command,exit_code=result.returncode))
        print(result.stdout,flush=True)
        assert result.returncode==0,result.stderr[-3000:]
        if index:assert 'CUDA_UNINITIALIZED' in result.stdout
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),scope='CPU fake-runtime lifecycle and exact recipe/command checks; help does not initialize CUDA. No GPU profiling evidence.'),indent=2)+'\n')

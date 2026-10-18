"""One CPU ABI regression before the resource-qualified GPU launch screen."""
import argparse
import json
from pathlib import Path
import subprocess


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    command = ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
               '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_query_resident_fit.py'),
               '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')]
    commands = [command]+[[str(root/'benchmarks/.venv/bin/python'),str(root/'benchmarks/training_perf'/name),'--help']
                         for name in ('small_sft_query_resident_fit_probe.py','small_sft_query_resident_fit_run.py')]
    rows = []
    for index,command in enumerate(commands):
        child = subprocess.run(command,capture_output=True,text=True,cwd=root,timeout=30)
        (output/f'command{index}.stdout').write_text(child.stdout);(output/f'command{index}.stderr').write_text(child.stderr)
        rows.append(dict(exit_code=child.returncode,command=command))
        assert child.returncode == 0,child.stderr[-2000:]
    (output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')

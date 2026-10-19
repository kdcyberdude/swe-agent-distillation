"""One bounded CPU-test/native-capture/actual-operand GPU experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compressible-extension',type=Path,required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    helpers = root/'benchmarks/training_perf'
    def run(name,command,timeout):
        with (output/(name+'.stdout')).open('x') as stdout,(output/(name+'.stderr')).open('x') as stderr:
            result = subprocess.run(command,stdout=stdout,stderr=stderr,timeout=timeout,cwd=root,
                env=dict(os.environ,PYTHONPATH=str(helpers)+os.pathsep+str(root)))
        assert result.returncode==0,(name,result.returncode)
    run('tests',['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest',
        'python','-m','pytest','-q',str(helpers/'test_small_sft_residual_rms_capture.py'),
        '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],45)
    model = output/'model'
    run('model',[str(root/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        str(helpers/'small_sft_residual_rms_capture_run.py'),'--output',str(model),
        '--candidate','optimized','--attention-cache','--resident-cache','--repeats','1',
        '--compressible-extension',str(args.compressible_extension)],210)
    states = [json.loads((model/f'rank{rank}.training-state.json').read_text()) for rank in range(6)]
    assert all(len(state['tensors'])==400 for state in states)
    for state in states[1:]:
        assert state['parameter_names']==states[0]['parameter_names']
        assert state['tensors']==states[0]['tensors']
    for rank in range(6):
        capture = json.loads((model/f'rank{rank}.residual-rms-capture.json').read_text())
        assert capture['restored'] and len(capture['state_binary_exports_skipped'])==1
        assert not (model/f'rank{rank}.training-state.safetensors').exists()
    run('actual',[sys.executable,str(helpers/'small_sft_residual_rms_actual.py'),'--output',str(model)],60)
    size = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    assert size<=2**30
    (output/'result.json').write_text(json.dumps(dict(passed=True,replica_state_tensors=400,
        output_bytes=size,model_binary_exports_created=0,diagnostic=True,
        scope='Native actual operand numerical admission; original model update and state checks remain distinct from candidate performance/quality'),indent=2)+'\n')

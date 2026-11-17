"""Exercise the real launcher up to its first process boundary, CPU only."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
sys.path.insert(0, str(root/'benchmarks/official_adk'))
spec = importlib.util.spec_from_file_location('fixed_control_probe', root/'benchmarks/official_adk/measure_single_gpu.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class Boundary(Exception):
    pass
observed = []
def process(command, **kwargs):
    assert '--competition-settings' in command
    assert '--models' in command and command[command.index('--models')+1] == 'e2b'
    observed.append(command)
    raise Boundary
module.subprocess.Popen = process
module.subprocess.check_output = lambda *args, **kwargs: ''
with tempfile.TemporaryDirectory(prefix='e4b-fixed-control-') as directory:
    directory = Path(directory)
    config = directory/'config.json'
    config.write_text(json.dumps(dict(e2b_concurrency=4,e4b_concurrency=4,max_num_seqs=64,
        max_num_batched_tokens=32768,setup_slots=2,order='published')))
    sys.argv = [str(spec.origin),'--config',str(config),'--repository-root',str(root),
        '--baseline',str(directory/'baseline'),'--gpu-uuid','cpu-fixture',
        '--output-root',str(directory/'outputs')]
    try:
        module.main()
    except Boundary:
        pass
assert len(observed) == 1
print(json.dumps(dict(passed=True,scope='Real fixed-control launch up to process boundary; no GPU, Docker, model or task execution.')))

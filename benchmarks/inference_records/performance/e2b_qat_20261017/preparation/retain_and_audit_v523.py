"""Run the unchanged full combined-cache closure, then conserve both native query mixes."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = HERE / 'shared_git_combined_P16384_loaded_v520'
namespace = runpy.run_path(str(HERE / 'retain_and_audit_v521.py'), run_name='__main__')
audit = namespace['audit']
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_query_mix_readout import run

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

control = HERE / 'prefill16384_v502_cache'
control_audit = read(control / 'closed_audit_P16384_v502_cache.json')
assert control_audit['valid_short_screen']
cohorts = [dict(label='native_P16384_control',
    per_gpu_audit=str(control / 'per_gpu_work_P16384_v502_cache.json'),
    window=str(Path(control_audit['run']) / 'performance/window.json')),
    dict(label='combined_cache_P16384_candidate', per_gpu_audit=str(PREP / 'per_gpu_work_v522.json'),
    window=str(audit.RUN / 'performance/window.json'))]
inputs = [Path(__file__), ROOT / 'benchmarks/training_perf/inference_adk_query_mix_readout.py',
    control / 'closed_audit_P16384_v502_cache.json', PREP / 'closed_audit_v521.json']
inputs += [Path(row[key]) for row in cohorts for key in ['per_gpu_audit', 'window']]
plan = dict(cohorts=cohorts,
    query_bins=[[512,'below512'],[2048,'512_to2047'],[8192,'2048_to8191'],
        [16384,'8192_to16383'],[32769,'16384_to32768']],
    input_sha256={str(path):sha(path) for path in inputs})
with (PREP / 'query_mix_plan_v523.json').open('x') as stream:
    stream.write(json.dumps(plan, indent=2) + '\n')
run(plan, PREP / 'query_mix_v523')

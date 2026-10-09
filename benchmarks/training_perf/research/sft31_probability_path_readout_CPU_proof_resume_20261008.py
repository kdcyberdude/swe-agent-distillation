"""Small stdlib prospective contract/oracle proof; no actual GPU results read."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_probability_path_readout_resume_20261008 as reader


def main():
    began = time.monotonic(); checks = []
    def passed(label, function):
        function(); checks.append(label)
    def rejects(label, function):
        try:
            function()
        except ValueError:
            checks.append(label); return
        raise AssertionError('Accepted unsafe contract: ' + label)
    def require(value):
        assert value
    def edit(value, key, replacement):
        result = copy.deepcopy(value); result[key] = replacement; return result
    prep = {'default_off': True, 'dispatch_allowed': False,
        'source_sha256': {'worker.py': 'a'*64}, 'keys': [0, 568, 996, 2046],
        'policy': {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6, 'row_rmse_multiplier': .0045}}
    op = {**copy.deepcopy(prep), 'default_off': False, 'dispatch_allowed': True,
        'source_sha256': {'worker.py': 'a'*64, 'review.json': 'b'*64},
        'root_source_admission': {'path': 'review.json', 'sha256': 'b'*64}}
    passed('exact root source additions accepted', lambda: reader.root_plan_contract(prep, op))
    rejects('unknown root addition rejected', lambda: reader.root_plan_contract(prep, {**op, 'unknown': True}))
    rejects('changed policy rejected', lambda: reader.root_plan_contract(prep, edit(op, 'policy', {})))
    rejects('changed selected keys rejected', lambda: reader.root_plan_contract(prep, edit(op, 'keys', [0])))
    rejects('held operation rejected', lambda: reader.root_plan_contract(prep, edit(op, 'dispatch_allowed', False)))
    rejects('replaced original source pin rejected', lambda: reader.root_plan_contract(prep, edit(op, 'source_sha256', {'worker.py': 'c'*64, 'review.json': 'b'*64})))
    rejects('unbound review source rejected', lambda: reader.root_plan_contract(prep, edit(op, 'source_sha256', {'worker.py': 'a'*64})))
    command = [str(reader.ROOT/'benchmarks/.venv/bin/python'),
        str(reader.HERE/'sft31_probability_path_operation_resume_20261008.py'),
        '--run', '--plan', str(reader.ADMITTED), '--output', '{output}']
    expanded = [x.replace('{output}', str(reader.JOB/'worker')) for x in command]
    manifest = {'label': reader.JOB.name, 'command': command, 'kind': 'diagnostic',
        'diagnostic_timing': True, 'gpus': [1], 'cpu_threads': 1, 'worker_threads': 1,
        'max_ram_gib': 8, 'timeout_seconds': 180, 'max_gpu_memory_mib': {'1':4096},
        'environment': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
    launch = {'command': expanded, 'gpus': [1], 'cores': [23],
        'environment': {'CUDA_VISIBLE_DEVICES': reader.TARGET['UUID'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
    receipt = {'label': reader.JOB.name, 'command': expanded, 'gpus':[1],
        'reason':'completed', 'exit_code':0, 'timed_out':False, 'wall_seconds':12.}
    passed('complete scoped synthetic manifest/launch/receipt accepted', lambda: reader.manifest_contract(manifest, launch, receipt))
    rejects('wrong GPU rejected', lambda: reader.manifest_contract(edit(manifest, 'gpus', [2]), launch, receipt))
    rejects('failed receipt rejected', lambda: reader.manifest_contract(manifest, launch, edit(receipt, 'exit_code', 1)))
    rejects('budget overrun rejected', lambda: reader.manifest_contract(manifest, launch, edit(receipt, 'wall_seconds',180.001)))
    rejects('non-diagnostic timing scope rejected', lambda: reader.manifest_contract(edit(manifest, 'diagnostic_timing',False), launch, receipt))
    rejects('wrong model argv rejected', lambda: reader.manifest_contract(edit(manifest, 'command', command+['--training']), launch, receipt))
    rejects('extra runtime environment rejected', lambda: reader.manifest_contract(edit(manifest,'environment',{'CUBLAS_WORKSPACE_CONFIG':':4096:8','TF32':'1'}),launch,receipt))
    expected = {'a': ('F32', [2,3]), 'b': ('BF16', [2])}
    entries = {'a': {'dtype':'F32','shape':[2,3],'data_offsets':[0,24]},
        'b': {'dtype':'BF16','shape':[2],'data_offsets':[24,28]}}
    passed('exact small shape/byte coverage accepted', lambda: reader.header_contract(entries,32,60,expected))
    bad = copy.deepcopy(entries); bad['b']['data_offsets']=[25,29]
    rejects('gapped payload rejected', lambda: reader.header_contract(bad,32,61,expected))
    bad = copy.deepcopy(entries); bad['a']['shape']=[3,2]
    rejects('wrong same-byte shape rejected', lambda: reader.header_contract(bad,32,60,expected))
    rejects('trailing payload rejected', lambda: reader.header_contract(entries,32,61,expected))
    scores = [-2., .5, 4.]; normalized = reader.normalized_row(scores)
    shifted = reader.normalized_row([x+20 for x in scores])
    passed('same-score F64 normalization mass and shift invariance', lambda: require(abs(math.fsum(normalized)-1)<1e-15 and max(abs(a-b) for a,b in zip(normalized,shifted))<1e-15))
    other = reader.normalized_row([-3., .5, 6.])
    maximum = max(scores); old_denominator = math.fsum(math.exp(x-maximum) for x in scores)
    wrong = [math.exp(x-maximum)/old_denominator for x in [-3., .5, 6.]]
    passed('old denominator substitution changes probability mass', lambda: require(abs(math.fsum(wrong)-1)>.5 and abs(math.fsum(other)-1)<1e-15))
    native_partial = [1e-4,-2e-4,4e-4]; cancellation = math.fsum(native_partial)
    passed('signed cancellation terms retained', lambda: require(cancellation != sum(abs(x) for x in native_partial)))
    worker_ast = ast.parse((reader.HERE/'sft31_probability_path_operation_resume_20261008.py').read_text())
    worker_text = ast.unparse(worker_ast)
    passed('baseline and bridge source gates before new hybrids', lambda: require(worker_text.index('if baseline_ok:')<worker_text.index('if bridge_ok:') and 'score_input=native[\'full_scores\']' in worker_text))
    text = (reader.HERE/'sft31_probability_path_readout_resume_20261008.py').read_text()
    tree = ast.parse(text)
    imports = [x for x in ast.walk(tree) if isinstance(x,(ast.Import,ast.ImportFrom))]
    passed('no Torch/model/framework import anywhere in CPU reader', lambda: require(all(not any(name in ast.unparse(x) for name in ('import torch','from torch','safetensors','transformers')) for x in imports)))
    passed('unchanged fixed gV metric helper and RMS anchor source-bound', lambda: require('from sft31_full_kv_readout_resume_20261008 import metrics' in text and "op['reference_global_RMS']['gV_reference64']" in text and "op['policy']" in text))
    default = subprocess.run([sys.executable,str(reader.HERE/'sft31_probability_path_readout_resume_20261008.py')],check=True,capture_output=True,text=True,timeout=5)
    observed = json.loads(default.stdout)
    passed('actual default-off subprocess reads no fixtures or framework', lambda: require(observed=={'status':'DEFAULT_OFF','framework_imports':0,'GPU_calls':0,'fixture_reads':0}))
    require(not any(x.startswith(('numpy','torch','triton','transformers','safetensors')) for x in sys.modules))
    result = {'schema':'sft31_probability_path_readout_CPU_proof_v1','status':'PASS',
        'checks':checks,'check_count':len(checks),'seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'source_sha256':{str(reader.HERE/n):hashlib.sha256((reader.HERE/n).read_bytes()).hexdigest() for n in (
            'sft31_probability_path_readout_resume_20261008.py',Path(__file__).name)},
        'actual_new_results_read':False,'actual_fixture_payloads_read':False,
        'framework_imports':0,'GPU_calls':0,'complete_actual_archive_admission_executed':False,
        'coverage_limit':'Pure source/manifest/header policy and tiny F64 normalization/cancellation oracles. Actual full archive binding, NumPy chunk math and large memory-map resources remain for root-admitted CPU execution.'}
    destination=reader.HERE/'sft31_probability_path_readout_CPU_proof_v1.json'
    with destination.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'checks':len(checks),'seconds':result['seconds'],'sha256':hashlib.sha256(destination.read_bytes()).hexdigest()}))


if __name__=='__main__':main()

"""Regrade the closed global-cast-policy canary without changing its gates."""
import csv
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save
from audit_singleton_fit import regrade
from inference_adk_metrics import parse_metrics


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-prefix-single5090-20261018-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    spec_path = HERE/'cast_prefix_spec_v1.json'; assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    spec = json.loads(spec_path.read_text()); work = Path(spec['work']); folder = work/'quality'
    report = dict(closed=True, receipt=receipt, cast_prefix_screen_passed=False, full_quality_qualified=False, sustained_50pct_qualified=False)
    launch_path = job/'worker/launch_command.json'
    if launch_path.exists():
        launch = json.loads(launch_path.read_text()); assert launch.count('TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1') == 1
        assert launch[launch.index('--gpus')+1] == 'device='+spec['gpu_uuid']
        report['explicit_launch_policy_verified'] = True
    if folder.exists():
        report.update(regrade(spec, folder)); observations = {}
        for path in folder.glob('worker_*.json'):
            rows = json.loads(path.read_text())['results']; assert len(rows) == 1
            row = rows[0]; observations[path.stem] = row
            assert row['GPU_UUID'] == spec['gpu_uuid'] and row['parallel'] == [1, 1, 1] and row['actual_layer_indices'] == list(range(60))
            assert row['full_attention_indices'] == list(range(5, 60, 6))
            assert row['model_dtype'] == 'torch.bfloat16' and row['KV_dtype'] == 'auto' and row['tied_head_embedding_weight'] is True
            assert (row['max_model_len'], row['max_num_seqs'], row['max_num_batched_tokens'], row['gpu_memory_utilization']) == (32768, 1, 2048, .9)
            assert row['use_v2_model_runner'] and row['async_scheduling'] and row['max_concurrent_batches'] == 2
            assert row['compiler_policy'] == dict(deterministic=False, batch_invariant=False, vllm_batch_invariant=False, emulate_precision_casts=True)
        report['worker_observations'] = observations
        result_path = folder/'result.json'
        if result_path.exists():
            result = json.loads(result_path.read_text()); assert set(observations) == {'worker_before', 'worker_after'}
            for key in ('responses', 'grades', 'short_prefix_passed', 'long_context_passed'):
                assert result[key] == report[key]
            for path in folder.glob('*.metrics.json'):
                value = json.loads(path.read_text()); metrics = parse_metrics(value['raw']); assert metrics == value['metrics']
                counts = [v for k, v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]; assert counts and all(v == 0 for v in counts)
            with (work/'boards.csv').open() as stream:
                boards = list(csv.DictReader(stream))
            assert {r['uuid'] for r in boards} == {spec['gpu_uuid']}
            assert min(float(r['monotonic_seconds']) for r in boards) < result['quality_start_monotonic'] < result['quality_end_monotonic'] < max(float(r['monotonic_seconds']) for r in boards)
            code = '''import ast,hashlib,json,pathlib
root=pathlib.Path('/run/cache'); rows=[]
for path in root.rglob('*.py'):
 try: tree=ast.parse(path.read_text())
 except (SyntaxError,UnicodeError): continue
 flags=[v.value for d in ast.walk(tree) if isinstance(d,ast.Dict) for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=='enable_fp_fusion' and isinstance(v,ast.Constant)]
 if flags: rows.append(dict(source=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),enable_fp_fusion=flags))
assert rows and all(v is False for r in rows for v in r['enable_fp_fusion'])
print(json.dumps(dict(verified=True,files=len(rows),entries=sum(len(r['enable_fp_fusion']) for r in rows),sources=rows)))
'''
            command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '256m',
                       '--mount', 'type=bind,src='+str(work)+',dst=/run,readonly', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                       '--entrypoint', '/usr/bin/python3', spec['image'], '-c', code]
            codegen = json.loads(subprocess.check_output(command, text=True)); save(HERE/'cast_prefix_codegen_policy_v1.json', codegen)
            report['generated_policy'] = dict(files=codegen['files'], entries=codegen['entries'], verified=True)
            report['board_interval_bracketed'] = True
            report['cast_prefix_screen_passed'] = receipt['exit_code'] == 0 and report['short_prefix_passed'] and report['long_context_passed']
    if receipt['exit_code'] != 0:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-20:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination = HERE.parent/'cast_prefix_v1'; retain(job, destination/'queue')
    if work.exists():
        retain(work, destination/'run')
    report['source_sha256'] = {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    save(HERE/'cast_prefix_closed_audit_v1.json', report)
    print(json.dumps({k: report.get(k) for k in ('closed', 'cast_prefix_screen_passed', 'responses', 'short_prefix_passed', 'long_context_passed')}))


if __name__ == '__main__':
    audit()

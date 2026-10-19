"""Independently regrade the closed PP6 cast-policy prefix and interval coverage."""
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save
from audit_prefix_replay import evaluate
from audit_partition import collector_closure
from inference_adk_readout_10m import boards, hardware
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_31b_cast_policy_prefix import verify_policy


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-policy-prefix-20261018-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    spec_path = HERE/'cast_policy_prefix_spec_v1.json'; assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    spec = json.loads(spec_path.read_text()); location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    if run is None:
        candidates = list((Path(spec['prepared'])/'runs').glob('*')) if (Path(spec['prepared'])/'runs').exists() else []
        assert len(candidates) <= 1; run = candidates[0] if candidates else None
    report = dict(closed=True, receipt=receipt, cast_policy_prefix_screen_passed=False, run=str(run) if run else None,
                  source_archives_verified=True, full_quality_qualified=False, sustained_50pct_qualified=False)
    if receipt['exit_code'] == 0:
        assert run is not None; report.update(evaluate(run, spec))
        for relative in ('native_cast_policy/before.json', 'prefix_replay/placement_before.json', 'prefix_replay/placement_after.json', 'native_cast_policy/after.json'):
            rows = json.loads((run/relative).read_text())['results']; verify_policy(rows); verify_placement(rows, spec['pp_layer_partition'])
        report['all_worker_native_cast_policy_verified'] = True
        code = '''import ast,hashlib,json,pathlib
root=pathlib.Path('/cache'); rows=[]
for path in sorted(root.rglob('*.py')):
 if path.is_symlink() or path.stat().st_size>4*1024**2: continue
 try: tree=ast.parse(path.read_text())
 except (SyntaxError,UnicodeError): continue
 flags=[v.value for d in ast.walk(tree) if isinstance(d,ast.Dict) for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=='enable_fp_fusion' and isinstance(v,ast.Constant)]
 if flags: rows.append(dict(relative=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),enable_fp_fusion=flags))
assert rows and all(v is False for row in rows for v in row['enable_fp_fusion'])
print(json.dumps(rows))
'''
        command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '256m',
                   '--mount', 'type=bind,src='+str(run/'cache/vllm')+',dst=/cache,readonly', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                   '--entrypoint', '/usr/bin/python3', spec['image'], '-c', code]
        generated = json.loads(subprocess.check_output(command, text=True, timeout=45)); report['generated_policy'] = generated
        report['collector_closure'] = collector_closure(run/'performance')
        start, end = report['quality_start_monotonic'], report['quality_end_monotonic']
        report['power_energy'] = boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
        report['hardware'] = hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
        report['observation_coverage_passed'] = report['power_energy']['min_power_coverage'] >= .995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
        report['cast_policy_prefix_screen_passed'] = report['all21_public_correct'] and report['all_prefixes_token_text_finish_identical'] and report['observation_coverage_passed']
    else:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-20:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination = HERE.parent/'cast_policy_prefix_v1'; retain(job, destination/'queue')
    if run is not None:
        retain(run, destination/'run')
    report['source_sha256'] = {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    save(HERE/'cast_policy_prefix_closed_audit_v1.json', report)
    print(json.dumps({k: report.get(k) for k in ('closed', 'cast_policy_prefix_screen_passed', 'all21_public_correct', 'all_prefixes_token_text_finish_identical', 'observation_coverage_passed')}))


if __name__ == '__main__':
    audit()

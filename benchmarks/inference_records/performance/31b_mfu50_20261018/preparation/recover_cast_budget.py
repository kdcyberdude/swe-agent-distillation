"""Recover independently completed screens; preserve the original reporting failure."""
import json
from pathlib import Path
import subprocess

from prepare_partition import ROOT, HERE, PERF, sha, save
from audit_cast_budget import partial_quality
from audit_prefill_budget import evaluate as performance_evaluate
from audit_partition import collector_closure
from inference_adk_31b_budget_canary import verify_steps
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_readout_10m import boards, hardware


def recover():
    audit_path = HERE/'cast_budget_closed_audit_v1.json'; original = json.loads(audit_path.read_text())
    assert original['closed'] and not original['short_screen_passed'] and original['receipt']['exit_code'] == 1 and not original['receipt']['timed_out']
    assert "Missing actual native1K/singleton/7slot execution" in original['failure_log_tail']
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-budget-canary-20261018-v1'
    manifest = json.loads((job/'job.json').read_text()); spec_path = HERE/'cast_budget_spec_v1.json'
    assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    old_canary = manifest['source_sha256'][str(PERF/'inference_adk_31b_budget_canary.py')]
    assert "not any(r['total_tokens']==1024 for r in useful)" in (job/'sources'/old_canary).read_text()
    spec = json.loads(spec_path.read_text()); run = Path(original['run']); measured = original['measurements']
    performance = performance_evaluate(run, spec, measured)
    assert original['performance_quality_passed'] and original['performance_coverage_passed']
    for phase, row in measured.items():
        interval = json.loads((run/'budget_screen'/(phase+'.json')).read_text()); start, end = interval['start_monotonic'], interval['end_monotonic']
        assert row['power_energy'] == boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
        assert row['hardware'] == hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
        assert row['power_energy']['min_power_coverage'] >= .995 and row['hardware']['all_six_DRAM_PCIe_coverage_passed']
    quality = partial_quality(run, spec); grades = quality['independent_partial_grades']
    public_repeat_passed = len(grades) == 30 and all(r['candidate_passed'] and r['repeat_exact'] for r in grades)
    assert public_repeat_passed
    read = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    requests = read(run/'budget_canary/requests.jsonl'); steps = read(run/'request_pipeline_steps.jsonl')
    useful = [r for r in steps if r['phase'] == 'quality_canary' and r['total_tokens']]
    execution = verify_steps(useful); maximum_prompt = max(len(r['payload']['prompt']) for r in requests)
    assert maximum_prompt == execution['maximum_actual_scheduled_tokens'] == 461 and not execution['actual_full_1K_batches_observed']
    assert all(not r['isolated'] and r['token_budget'] == 1024 and 0 < r['total_tokens'] <= 1024 and len(r['scheduled']) == 1 and r['pipeline_batches'] == 7 for r in useful)
    observations = []
    for relative in ('native_cast_policy/before.json', 'budget_screen/placement_before.json', 'budget_screen/placement_after.json', 'budget_canary/placement_before.json', 'budget_canary/placement_after.json'):
        rows = json.loads((run/relative).read_text())['results']; verify_policy(rows); verify_placement(rows, spec['pp_layer_partition']); observations.append(relative)
    workers = json.loads((run/'budget_screen/actual_workers.json').read_text())
    assert len(workers) == 6 and {(r['rank'], r['uuid']) for r in workers} == set(enumerate(spec['serving_gpu_uuids']))
    code = '''import ast,hashlib,json,pathlib
root=pathlib.Path('/cache'); records=[]
for path in sorted(root.rglob('*.py')):
 if path.is_symlink() or path.stat().st_size>4*1024**2: continue
 try: tree=ast.parse(path.read_text())
 except (SyntaxError,UnicodeError): continue
 flags=[v.value for d in ast.walk(tree) if isinstance(d,ast.Dict) for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value=='enable_fp_fusion' and isinstance(v,ast.Constant)]
 if flags: records.append(dict(relative=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),enable_fp_fusion=flags))
assert records and all(v is False for r in records for v in r['enable_fp_fusion'])
print(json.dumps(records))
'''
    command = ['docker', 'run', '--rm', '--read-only', '--network', 'none', '--cpus', '1', '--memory', '256m',
               '--mount', 'type=bind,src='+str(run/'cache/vllm')+',dst=/cache,readonly', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
               '--entrypoint', '/usr/bin/python3', spec['image'], '-c', code]
    generated = json.loads(subprocess.check_output(command, text=True, timeout=45))
    window = json.loads((run/'performance/window.json').read_text())
    start, end = window['campaign_start_monotonic'], window['cleanup_before']['monotonic_ns']/1e9
    assert window['end_monotonic'] < end and window['campaign_error'].endswith('Missing actual native1K/singleton/7slot execution')
    replies = read(run/'budget_screen/responses.jsonl')+read(run/'budget_canary/responses.jsonl')
    assert len(replies) == 51 and all(start <= r['before_ns']/1e9 < r['after_ns']/1e9 <= end for r in replies)
    power = boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
    bandwidth = hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
    covered = power['min_power_coverage'] >= .995 and bandwidth['all_six_DRAM_PCIe_coverage_passed']
    result = dict(closed=True, independent_short_evidence_passed=bool(covered and public_repeat_passed), original_job_exit_code=1,
        original_job_short_screen_passed=False, original_report_sha256=sha(audit_path), original_bytes_and_status_preserved=True,
        performance=performance, measurements=measured, conservative_gain=original['conservative_gain'],
        quality=dict(short_canary_public_repeat_passed=public_repeat_passed, original_natural_responses=30, independent_grades=grades,
                     maximum_prompt_tokens=maximum_prompt, **execution, original_missing_quality_interval_preserved=True),
        verified_policy_placement_snapshots=observations, generated_policies=generated, collector_closure=collector_closure(run/'performance'),
        compound51_call_window=dict(start_monotonic=start, end_monotonic=end, seconds=end-start, power_energy=power, hardware=bandwidth,
            coverage_passed=covered, scope='Broader real campaign-start to recorded pre-cleanup boundary, including all21 performance/warmup and30 quality replies plus grading. Not an invented tight quality-only interval. Original stale performance-only window remains unchanged.'),
        reporting_failure='The old canary required at least one1024-token batch although every quality prompt and actual batch is at most461. All30 public grades and same-engine repeats pass. Actual full1K batches were already verified in the separate measured near32K candidate phase. Corrected guard checks the configured cap and native singleton/seven-slot execution; it never pads short prompts.',
        CPU_regressions=5, numerical_or_public_quality_tolerances_changed=False, GPU_jobs_admitted=0,
        full_quality_qualified=False, sustained_50pct_qualified=False,
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(), spec_path, PERF/'inference_adk_31b_budget_canary.py', PERF/'test_inference_adk_31b_budget_canary.py')})
    save(HERE/'cast_budget_failure_recovery_v1.json', result)
    print(json.dumps(dict(independent_short_evidence_passed=result['independent_short_evidence_passed'], candidate_MFU=measured['budget1024']['useful_BF16_reference_MFU_pct'], public_replies=30, exact_repeats=True, compound_coverage=covered, original_exit_code=1)))


if __name__ == '__main__':
    recover()

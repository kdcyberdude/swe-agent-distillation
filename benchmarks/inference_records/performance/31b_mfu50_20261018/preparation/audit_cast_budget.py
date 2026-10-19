"""Close cast-preserving performance/quality screens without promoting failures."""
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save
from audit_partition import collector_closure, work
from audit_prefill_budget import evaluate as performance_evaluate
from audit_budget_canary import evaluate as quality_evaluate, CASES, CAPS
from inference_adk_31b_prefill_budget_screen import PHASES, server_phase_rates
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_readout_10m import boards, hardware
from inference_quality import code_answer, datasets, numeric_answer, sandbox


def measurements(run, spec):
    result = {}
    for phase, _ in PHASES:
        path = run/'budget_screen'/(phase+'.json')
        if not path.exists():
            continue
        interval = json.loads(path.read_text()); start, end = interval['start_monotonic'], interval['end_monotonic']
        generated = [len(r['reply']['choices'][0]['token_ids']) for r in interval['responses']]
        assert len(generated) == 6 and end > start
        useful = sum(map(work, generated)); elapsed = end-start
        result[phase] = dict(wall_seconds=elapsed, useful_FLOPs=useful, useful_BF16_reference_MFU_pct=100*useful/(elapsed*1124.1e12),
            uncached_prefill_tokens_per_full_wall_second=188934/elapsed, output_tokens_per_full_wall_second=sum(generated)/elapsed,
            decode_queries_excluding_first_per_full_wall_second=(sum(generated)-6)/elapsed,
            server_phase_rates=server_phase_rates(run/'budget_screen', phase, generated),
            hardware=hardware(run/'performance', start, end, spec['serving_gpu_uuids']),
            power_energy=boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids']))
    return result


def partial_quality(run, spec):
    """Regrade partial replies without inventing a missing interval or summary."""
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    folder = run/'budget_canary'; requests = read(folder/'requests.jsonl'); responses = read(folder/'responses.jsonl')
    logged = read(folder/'grades.jsonl'); assert len(responses) <= len(requests) <= 30 and len(logged) <= len(responses)
    data = datasets(spec); reference = spec['b1_reference']
    for path, digest in reference['sha256'].items():
        assert sha(Path(path)) == digest
    inputs = {(r['dataset'], r['index']): r['prompt_token_ids'] for r in read(Path(spec['reference_requests']))}
    stock = {(r['dataset'], r['index']): r for r in read(Path(reference['outputs']))}
    scores = {(r['dataset'], r['index']): r['passed'] for r in read(Path(reference['grades']))}
    order = [(repeat, kind, index) for repeat in (0, 1) for kind, index in CASES]; results = []; previous = {}
    for call, (request, expected) in enumerate(zip(requests, order), 1):
        repeat, kind, index = expected; key = kind, index
        assert (request['call'], request['repeat'], request['dataset'], request['index']) == (call, repeat, kind, index)
        assert request['payload'] == dict(model=spec['overrides']['model'], prompt=inputs[key], add_special_tokens=False, temperature=0., seed=42, max_tokens=CAPS[kind], return_token_ids=True)
        if call > len(responses):
            break
        row = responses[call-1]; assert row['call'] == call and len(row['reply']['choices']) == 1
        choice = row['reply']['choices'][0]; usage = row['reply']['usage']; assert scores[key] is True
        assert choice['index'] == 0 and 0 < len(choice['token_ids']) <= CAPS[kind] and choice['finish_reason'] in ('stop', 'length')
        assert usage['prompt_tokens'] == len(inputs[key]) and usage['completion_tokens'] == len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens'] == 0
        exact = all(choice[k] == stock[key][k] for k in ('token_ids', 'text'))
        if exact:
            passed = True
        elif kind == 'humaneval':
            passed = sandbox(code_answer(choice['text'], data[kind][index]), data[kind][index], spec['docker_image'])
        else:
            answer = numeric_answer(choice['text']); passed = answer is not None and answer == numeric_answer(data[kind][index]['answer'])
        stable = key not in previous or all(choice[k] == previous[key][k] for k in ('token_ids', 'text', 'finish_reason'))
        record = dict(call=call, repeat=repeat, dataset=kind, index=index, native_B1_passed=True, candidate_passed=bool(passed), native_B1_tokens_and_text_identical=exact)
        if call <= len(logged):
            assert logged[call-1] == record
        results.append(record | dict(repeat_exact=stable)); previous[key] = choice
        if not passed or not stable:
            assert call == len(requests) == len(responses)
    return dict(original_natural_responses=len(responses), independent_partial_grades=results, short_canary_passed=False,
                work_interval_recovered=False, scope='Partial original replies only; original terminal status and missing summary/interval remain unchanged.')


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-budget-canary-20261018-v1'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    path = HERE/'cast_budget_spec_v1.json'; assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text()); location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    if run is None:
        candidates = list((Path(spec['prepared'])/'runs').glob('*')) if (Path(spec['prepared'])/'runs').exists() else []
        assert len(candidates) <= 1; run = candidates[0] if candidates else None
    report = dict(closed=True, receipt=receipt, run=str(run) if run else None, short_screen_passed=False, full_quality_qualified=False, sustained_50pct_qualified=False)
    if run is not None:
        report['measurements'] = measurements(run, spec)
        if len(report['measurements']) == 3:
            try:
                report['performance'] = performance_evaluate(run, spec, report['measurements'])
                report['performance_quality_passed'] = True
            except ValueError as error:
                report['performance_quality_passed'] = False; report['performance_gate_error'] = str(error)
            report['performance_coverage_passed'] = all(r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage'] >= .995 for r in report['measurements'].values())
            report['conservative_gain'] = min(report['measurements'][p]['wall_seconds'] for p in ('budget2048_before', 'budget2048_after'))/report['measurements']['budget1024']['wall_seconds']
        folder = run/'budget_canary'
        if (folder/'result.json').exists():
            report['quality'] = quality_evaluate(run, spec)
            start, end = report['quality']['quality_start_monotonic'], report['quality']['quality_end_monotonic']
            report['quality']['power_energy'] = boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
            report['quality']['hardware'] = hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
            report['quality']['observation_coverage_passed'] = report['quality']['power_energy']['min_power_coverage'] >= .995 and report['quality']['hardware']['all_six_DRAM_PCIe_coverage_passed']
        elif folder.exists():
            report['quality'] = partial_quality(run, spec)
        observations = []
        for relative in ('native_cast_policy/before.json', 'budget_screen/placement_before.json', 'budget_screen/placement_after.json', 'budget_canary/placement_before.json', 'budget_canary/placement_after.json', 'native_cast_policy/after.json'):
            file = run/relative
            if file.exists():
                rows = json.loads(file.read_text())['results']; verify_policy(rows); verify_placement(rows, spec['pp_layer_partition']); observations.append(relative)
        report['verified_policy_placement_snapshots'] = observations
        if receipt['exit_code'] == 0:
            assert len(observations) == 6
            report['collector_closure'] = collector_closure(run/'performance')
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
            report['generated_policies'] = json.loads(subprocess.check_output(command, text=True, timeout=45))
            original = json.loads((job/'worker/diagnostic_measurement.json').read_text()); performance_evaluate(run, spec, original)
            assert all(original[p]['hardware'] == report['measurements'][p]['hardware'] and original[p]['power_energy'] == report['measurements'][p]['power_energy'] for p in original)
            report['short_screen_passed'] = bool(report.get('performance_quality_passed') and report.get('performance_coverage_passed') and report.get('quality', {}).get('short_canary_passed') and report['quality'].get('observation_coverage_passed'))
    if receipt['exit_code'] != 0:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-20:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination = HERE.parent/'cast_budget_v1'; retain(job, destination/'queue')
    if run is not None:
        retain(run, destination/'run')
    report['source_sha256'] = {str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    save(HERE/'cast_budget_closed_audit_v1.json', report)
    print(json.dumps(dict(closed=True, short_screen_passed=report['short_screen_passed'], candidate_MFU=report.get('measurements', {}).get('budget1024', {}).get('useful_BF16_reference_MFU_pct'), quality_passed=report.get('quality', {}).get('short_canary_passed'))))


if __name__ == '__main__':
    audit()

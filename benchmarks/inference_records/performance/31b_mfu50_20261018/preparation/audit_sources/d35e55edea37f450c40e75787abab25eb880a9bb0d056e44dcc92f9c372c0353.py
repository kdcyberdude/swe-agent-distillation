"""Independently grade one closed fixed quality shard and its complete provenance."""
import argparse
import csv
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT, HERE, sha, save
from audit_partition import collector_closure
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware
from inference_quality import code_answer, datasets, numeric_answer, sandbox


def device_provenance(job, run, spec, start, end, observed_hardware):
    launch=json.loads((job/'launch.json').read_text());config=json.loads((run/'server_config.json').read_text())
    assert launch['gpus']==list(range(6)) and launch['uuids']==spec['serving_gpu_uuids']
    assert launch['environment']['CUDA_VISIBLE_DEVICES']==','.join(spec['serving_gpu_uuids'])
    assert (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'])==(1,6,1)
    assert config['serving_image_id']==spec['image_id']
    assert {v['uuid'] for v in observed_hardware['per_gpu'].values()}==set(spec['serving_gpu_uuids'])
    with (run/'performance/boards.csv').open() as stream:rows=list(csv.DictReader(stream))
    maximum={u:max(int(r['vram_used_bytes']) for r in rows if r['uuid']==u and start<=float(r['monotonic_seconds'])<=end and r['vram_used_bytes']) for u in spec['serving_gpu_uuids']}
    assert all(v>2*2**30 for v in maximum.values()),'Require model memory on every leased visible device'
    return dict(verified=True,ordered_visible_UUIDs=launch['uuids'],model_VRAM_observed_bytes=maximum,
        scope='Recorded exact native launch CUDA visibility/order,TP1PP6DP1 image/config,all-six counter identities and model VRAM during work. This does not invent a missing live PID snapshot.')


def audit(shard, offset, version):
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    name = f'cast_quality_shard{shard:02d}_offset{offset:03d}_{version}'
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/f'adk-31b-cast-quality-shard{shard:02d}-offset{offset:03d}-20261018-{version}'
    if not (job/'receipt.json').exists():
        print(json.dumps(dict(closed=False, shard=shard, offset=offset))); return
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    path = HERE/(name+'_spec.json'); assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text()); plan = json.loads(Path(spec['full_quality_plan']).read_text())
    assert sha(Path(spec['full_quality_plan'])) == spec['full_quality_plan_sha256']
    cases = [(r['dataset'], r['zero_based_dataset_index']) for r in plan['proposed_shards'][shard]['cases']][offset:]
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    reference = spec['b1_reference']
    for name_, digest in reference['sha256'].items():
        assert sha(Path(name_)) == digest
    inputs = {(r['dataset'], r['index']): r['prompt_token_ids'] for r in read(Path(spec['reference_requests']))}
    assert sha(Path(spec['reference_requests'])) == plan['source_sha256'][spec['reference_requests']]
    stock = {(r['dataset'], r['index']): r for r in read(Path(reference['outputs']))}
    scores = {(r['dataset'], r['index']): r['passed'] for r in read(Path(reference['grades']))}; data = datasets(spec)
    location = job/'worker/campaign_location.json'; run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report = dict(closed=True, receipt=receipt, shard_number=shard, case_offset=offset, expected_cases=len(cases), shard_no_loss_qualified=False, completed_segment_no_loss_qualified=False,
        native_correct_candidate_incorrect=[], independent_grades=[], full_quality_qualified=False, sustained_50pct_qualified=False)
    if run is not None:
        folder = run/'quality_shard'; requests = read(folder/'requests.jsonl'); responses = read(folder/'responses.jsonl'); logged = read(folder/'grades.jsonl')
        assert 0 <= len(logged) <= len(responses) <= len(requests) <= len(cases)
        for call, (request, key) in enumerate(zip(requests, cases), 1):
            kind, index = key; cap = dict(gsm8k=512, humaneval=1024, retrieval=128)[kind]
            assert (request['call'], request['dataset'], request['index']) == (call, kind, index)
            assert request['payload'] == dict(model=spec['overrides']['model'], prompt=inputs[key], add_special_tokens=False, temperature=0., seed=42, max_tokens=cap, return_token_ids=True)
            if call > len(responses):
                break
            row = responses[call-1]; reply = row['reply']; assert row['call'] == call and row['before_ns'] < row['after_ns'] and len(reply['choices']) == 1
            choice = reply['choices'][0]; usage = reply['usage']; assert choice['index'] == 0 and choice['finish_reason'] in ('stop', 'length') and 0 < len(choice['token_ids']) <= cap
            assert usage['prompt_tokens'] == len(inputs[key]) and usage['completion_tokens'] == len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens'] == 0
            exact = all(choice[k] == stock[key][k] for k in ('token_ids', 'text'))
            if exact:
                passed = scores[key]
            elif kind == 'humaneval':
                passed = sandbox(code_answer(choice['text'], data[kind][index]), data[kind][index], spec['docker_image'])
            else:
                answer = numeric_answer(choice['text']); passed = answer is not None and answer == numeric_answer(data[kind][index]['answer'])
            grade = dict(call=call, dataset=kind, index=index, original_B1_passed=scores[key], candidate_passed=bool(passed), original_B1_tokens_text_identical=exact,
                prompt_tokens=len(inputs[key]), generated_tokens=len(choice['token_ids']))
            if call <= len(logged):
                assert grade == logged[call-1]
            report['independent_grades'].append(grade)
            if scores[key] and not passed:
                report['native_correct_candidate_incorrect'].append(dict(dataset=kind, index=index)); assert call == len(requests) == len(responses)
        report['completed_responses'] = len(responses)
        result_path = folder/'result.json'
        if result_path.exists():
            result = json.loads(result_path.read_text()); assert len(logged) == len(responses) == len(requests)
            timing=spec.get('quality_deadline_seconds',560),spec.get('quality_counter_lifetime_seconds',660)
            assert timing in ((560,660),(980,1100))
            assert (result.get('quality_deadline_seconds',560),result.get('quality_counter_lifetime_seconds',660))==timing
            for group in ('gb20x','ad10x'):
                command=json.loads((run/'performance'/(group+'.command.json')).read_text())
                assert '--duration='+str(timing[1]) in command
            report['declared_quality_deadline_seconds'],report['actual_collector_lifetime_seconds']=timing
            assert result['shard_number'] == shard and result['case_offset'] == offset and result['completed_responses'] == len(responses)
            assert result['all_selected_cases_completed'] == (len(responses) == len(cases))
            assert result['native_correct_candidate_incorrect'] == report['native_correct_candidate_incorrect']
            assert result['shard_no_loss'] == (len(responses) == len(cases) and not report['native_correct_candidate_incorrect'])
            for label in ('before', 'after'):
                workers = json.loads((folder/(label+'.json')).read_text())['results']; verify_policy(workers); verify_placement(workers, spec['pp_layer_partition'])
                values = json.loads((folder/(label+'.metrics.json')).read_text()); parsed = parse_metrics(values['raw']); assert parsed == values['metrics']
                counters = [v for k, v in parsed.items() if k.startswith('vllm:num_preemptions_total{')]; assert counters and all(v == 0 for v in counters)
            start, end = result['quality_start_monotonic'], result['quality_end_monotonic']; assert all(start <= r['before_ns']/1e9 < r['after_ns']/1e9 <= end for r in responses)
            steps = [r for r in read(run/'request_pipeline_steps.jsonl') if r['phase'] == 'quality_shard_'+str(shard) and r['total_tokens']]
            assert steps and all(not r['isolated'] and r['token_budget'] == 1024 and 0 < r['total_tokens'] <= 1024 and len(r['scheduled']) == 1 and r['pipeline_batches'] == 7 for r in steps)
            assert result['maximum_actual_scheduled_tokens'] == max(r['total_tokens'] for r in steps)
            report['quality_power_energy'] = boards(run/'performance/boards.csv', start, end, spec['serving_gpu_uuids'])
            report['quality_hardware'] = hardware(run/'performance', start, end, spec['serving_gpu_uuids'])
            report['quality_coverage_passed'] = report['quality_power_energy']['min_power_coverage'] >= .995 and report['quality_hardware']['all_six_DRAM_PCIe_coverage_passed']
            report['native_launch_device_provenance']=device_provenance(job,run,spec,start,end,report['quality_hardware'])
            owner_path = folder/'actual_workers.json'
            if owner_path.exists():
                actual = json.loads(owner_path.read_text())['workers']; assert len(actual) == 6 and {(r['rank'], r['uuid']) for r in actual} == set(enumerate(spec['serving_gpu_uuids']))
                assert all(r['name'] == 'VLLM::Worker_PP'+str(r['rank']) for r in actual); report['actual_GPU_owner_mapping_verified'] = True
            else:
                report['actual_GPU_owner_mapping_verified'] = False
            whole = json.loads((job/'whole_job_window.json').read_text()); assert whole['start_monotonic'] < start < end < whole['end_monotonic']
            report['whole_cold_model_seconds'] = whole['end_monotonic']-whole['start_monotonic']
            report['whole_cold_model_power_energy'] = boards(job/'whole_job_boards.csv', whole['start_monotonic'], whole['end_monotonic'], spec['serving_gpu_uuids'])
            report['whole_cold_model_power_coverage_passed'] = report['whole_cold_model_power_energy']['min_power_coverage'] >= .995
            report['budget_exhausted'] = result['budget_exhausted']; report['next_case_offset'] = offset+len(responses)
            report['completed_segment_no_loss_qualified'] = receipt['exit_code'] == 0 and bool(responses) and not report['native_correct_candidate_incorrect'] and report['quality_coverage_passed'] and report['whole_cold_model_power_coverage_passed'] and report['native_launch_device_provenance']['verified']
            report['shard_no_loss_qualified'] = report['completed_segment_no_loss_qualified'] and result['all_selected_cases_completed']
            if receipt['exit_code'] == 0:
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
                report['generated_policy_sources'] = json.loads(subprocess.check_output(command, text=True, timeout=45))
        report['run'] = str(run)
    if receipt['exit_code'] != 0:
        report['failure_log_tail'] = '\n'.join((job/'log.txt').read_text().splitlines()[-20:])
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination = HERE.parent/name; retain(job, destination/'queue')
    if run is not None:
        retain(run, destination/'run')
    report['source_sha256'] = {str(source):sha(source)};report['auditor_source_archive']=str(archive)
    save(HERE/(name.removesuffix('_'+version)+'_closed_audit_'+version+'.json'), report)
    print(json.dumps({k:report.get(k) for k in ('closed', 'shard_number', 'completed_responses', 'shard_no_loss_qualified', 'native_correct_candidate_incorrect', 'next_case_offset')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--shard', type=int, required=True); parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--version', choices=('v1','v2','v3','v4','v5'), default='v5')
    args = parser.parse_args(); audit(args.shard, args.offset, args.version)

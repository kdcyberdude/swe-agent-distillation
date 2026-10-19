"""Closed GSPO evidence; complete-event bounds avoid crediting unfinished work."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def work_bounds(events, low, high):
    useful = lambda e: e['useful_flops_estimate']
    lower = sum(useful(e) for e in events if low <= e['start'] and e['end'] <= high)
    upper = sum(useful(e) for e in events if e['start'] < high and e['end'] > low)
    return lower, upper


def sustained_mfu_qualified(report, threshold):
    updates = report.get('roi600_useful_updates_per_rank', [])
    ranks = report.get('nonzero_attention_vjp_qualified_ranks', [])
    windows = report.get('sustained600', [])
    return (not report['diagnostic'] and report.get('mfu600_lower_percent', 0) > threshold
        and report.get('same_window_hardware', {}).get('complete_cycle_900_qualified', False)
        and sorted(w['minute'] for w in windows) == list(range(1, 11))
        and all(w.get('mfu_lower_percent', 0) > threshold for w in windows)
        and len(updates) == 6 and all(n > 0 for n in updates)
        and report['behavior_density_qualified'] and report['attention_numerical_gates_complete']
        and sorted(ranks) == list(range(6)))


def analyze(job):
    job = Path(job)
    manifest = json.loads((job / 'job.json').read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    controller = json.loads((job / 'worker/controller.json').read_text())
    if receipt['exit_code'] or not controller['passed'] or not controller['closed']:
        raise ValueError('Failed/unclosed jobs cannot establish GSPO performance')
    for digest in manifest['source_sha256'].values():
        if hashlib.sha256((job / 'sources' / digest).read_bytes()).hexdigest() != digest:
            raise ValueError('Archived source snapshot differs from its pin')
    ranks = [json.loads((job / f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
    launch = json.loads((job / 'launch.json').read_text())
    if any(not r['passed'] or not r['closed'] or r['objective'] != 'GSPO' or r['rank'] != i
           or r['gpu_uuid'].lower().removeprefix('gpu-') != launch['uuids'][i].lower().removeprefix('gpu-')
           for i, r in enumerate(ranks)):
        raise ValueError('Six actual closed GSPO training ranks are required')
    spec = importlib.util.spec_from_file_location('small_gspo_contract', HERE / 'small_gspo/contract.py')
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    for rank in ranks:
        contract.validate_config(rank['effective_config'])
    digest = manifest['source_sha256'][str(HERE / 'references.json')]
    references = json.loads((job / 'sources' / digest).read_text())
    capacity = sum(references['gpus'][name]['dense_bf16_fp32_acc_tflops']
                   for name in references['installed']['training_gpu_models'])*1e12
    report = dict(job=str(job), objective='GSPO', dense_bf16_capacity_tflops=capacity/1e12,
        whole_job_wall_seconds=controller['wall_seconds'],
        diagnostic=any(r['diagnostic'] for r in ranks), training_quality_qualified=False,
        cycles_per_rank=[len(r['steps']) for r in ranks],
        useful_updates_per_rank=[sum(s['useful_update'] for s in r['steps']) for r in ranks],
        zero_variance_groups_per_rank=[sum(g['zero_variance'] for g in r['reward_groups']) for r in ranks],
        phase_seconds_per_rank=[dict(rank=r['rank'], **{phase:sum(e['end']-e['start'] for e in r['events']
            if e['phase'] == phase) for phase in ('generation', 'learner', 'reward', 'policy_evaluation')}) for r in ranks])
    report['attention_numerical_gates_per_rank'] = [dict(rank=r['rank'],
        gates=r.get('optimized_attention', {}).get('gates', {})) for r in ranks]
    report['nonzero_attention_vjp_qualified_ranks'] = [r['rank'] for r in ranks
        if set(r.get('optimized_attention', {}).get('gates', {})) == {'local', 'global'}
        and all(g['passed'] and g['incoming_nonzero'] for g in r['optimized_attention']['gates'].values())]
    report['attention_numerical_gates_complete'] = all(
        set(r.get('optimized_attention', {}).get('gates', {})) == {'local', 'global'}
        and all(g['passed'] for g in r['optimized_attention']['gates'].values()) for r in ranks)
    report['retained_behavior_groups_per_rank'] = [len(list(
        (job / f'worker/consumer/run/rank{i}').glob('behavior-group-*.pt'))) for i in range(6)]
    report['behavior_density_qualified'] = all(
        r.get('behavior_probability_source') == 'Native sampled token scores; full-response sequence GSPO ratio'
        and report['retained_behavior_groups_per_rank'][i] == len(r['steps'])
        for i, r in enumerate(ranks))
    common_cycles = min(len(r['steps']) for r in ranks)
    report['cycles'] = []
    for index in range(common_cycles):
        low = min(r['steps'][index]['start'] for r in ranks)
        high = max(r['steps'][index]['end'] for r in ranks)
        work = sum(sum(e['useful_flops_estimate'] for e in r['events'][r['steps'][index]['event_cursor']:
            r['steps'][index+1]['event_cursor'] if index+1 < len(r['steps']) else len(r['events'])]) for r in ranks)
        report['cycles'].append(dict(step=index+1, seconds=high-low,
            useful_flops_estimate=work, approximate_mfu_percent=100*work/((high-low)*capacity)))
    report['sustained_mfu10_qualified'] = False
    report['sustained_mfu50_qualified'] = False
    report['readout_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if 'measurement_start' in ranks[0]:
        if report['diagnostic']:
            raise ValueError('Profiled runs cannot qualify sustained MFU')
        sys.path[:0] = [str(HERE / 'rl_baselines'), str(HERE)]
        spec = importlib.util.spec_from_file_location('small_gspo_interval_readout', HERE / 'rl_baselines/readout.py')
        intervals = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(intervals)
        report['same_window_hardware'] = intervals.analyze(job, energy_counter=True)
        low = ranks[0]['measurement_start']
        events = [e for r in ranks for e in r['events']]
        report['sustained600'] = []
        for minute in range(10):
            first, last = low+minute*60, low+(minute+1)*60
            lower, upper = work_bounds(events, first, last)
            report['sustained600'].append(dict(minute=minute+1,
                mfu_lower_percent=100*lower/(60*capacity), mfu_upper_percent=100*upper/(60*capacity)))
        lower, upper = work_bounds(events, low, low+600)
        report['mfu600_lower_percent'] = 100*lower/(600*capacity)
        report['mfu600_upper_percent'] = 100*upper/(600*capacity)
        report['roi600_useful_updates_per_rank'] = [sum(s['useful_update']
            and low <= s['start'] and s['end'] <= low+600 for s in r['steps']) for r in ranks]
        report['sustained_mfu10_qualified'] = sustained_mfu_qualified(report, 10)
        report['sustained_mfu50_qualified'] = sustained_mfu_qualified(report, 50)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('cycles', 'sustained_mfu10_qualified', 'sustained_mfu50_qualified')}, indent=2))

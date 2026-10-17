"""Closed-run GSPO evidence; conservative fixed600-second MFU bounds."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rl_baselines'))
from common import sha, write
from readout import analyze, byte_window, energy_delta
from large_gspo_state_compare import source_digest


def work_bounds(events, low, high):
    lower = upper = 0.
    for event in events:
        start, end, work = event['start'], event['end'], event['useful_flops_estimate']
        if not all(math.isfinite(x) for x in (start, end, work)) or end <= start or work < 0:
            raise ValueError('Finite ordered nonnegative useful-work events required')
        if low <= start and end <= high:
            lower += work
        if start < high and end > low:
            upper += work
    return lower, upper


def actual_input_coverage(ranks):
    """Nonzero actual incoming gradients on both installed GPU architectures.

    A naturally zero-advantage rank cannot supply a nonzero local VJP probe.
    Every GPU still needs its synthetic paired gates and a real global update.
    """
    coverage = {name: [] for name in ('SM89', 'SM120')}
    for rank in ranks:
        architecture = { (8, 9): 'SM89', (12, 0): 'SM120' }.get(tuple(rank.get('gpu_sm', ())))
        gates = rank.get('gspo_actual_input_gates', {})
        if architecture and set(gates) == {'local', 'global'} and all(
                g['passed'] and g['incoming_nonzero'] for g in gates.values()):
            coverage[architecture].append(rank['rank'])
    return dict(qualified=all(coverage.values()), qualified_ranks=coverage)


def require_paired_numerics(rank):
    gates = rank.get('gspo_attention_FP64_gates', [])
    expected = {(dim, length) for dim in (256, 512) for length in (129, 257, 1037)}
    if len(gates) != 6 or {(g['dim'], g['length']) for g in gates} != expected:
        raise ValueError('Six paired attention gates required on every GPU')
    for gate in gates:
        comparisons = gate.get('forward_QKV', {})
        if (not gate['passed'] or gate['relative_l2_limit'] != .02
                or set(comparisons) != {'native', 'candidate'}
                or any(len(rows) != 4 or any(not row['passed'] or not row['finite']
                    or not math.isfinite(row['relative_l2']) or row['relative_l2'] > .02
                    for row in rows) for rows in comparisons.values())):
            raise ValueError('Passed native/candidate forward/QKV FP64 comparisons required')


def summarize(job):
    job = Path(job)
    report = analyze(job, energy_counter=True)
    ranks = [json.loads((job / f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
    if any(r.get('instrumented') or r['objective'] != 'GSPO' or (r['context'], r['lora_rank'], r['group_size']) != (32768, 32, 2)
           for r in ranks):
        raise ValueError('Actual GSPO/32768/rank32/G2 ranks required')
    for rank in ranks:
        require_paired_numerics(rank)
    manifest = json.loads((job / 'job.json').read_text())
    for path, digest in manifest['source_sha256'].items():
        if sha(job / 'sources' / digest) != digest:
            raise ValueError('Retained source snapshot changed: ' + path)
    command = manifest['command']
    plan_path = command[command.index('--plan')+1]
    plan = json.loads((job/'sources'/source_digest(manifest, plan_path)).read_text())
    if plan.get('resident_learner'):
        from large_gspo_resident import require_admission, require_configuration
        proof = require_admission(job/'sources'/source_digest(manifest, plan['resident_admission_file']))
        require_configuration(proof, plan, manifest)
        if (proof['checkpoint_stat'] != plan['checkpoint_stat']
                or proof['model_config_sha256'] != plan['model_config_sha256']):
            raise ValueError('Resident matched-state admission uses a different checkpoint')
    low = report['measurement_start']
    high = low + 600
    events = [e for rank in ranks for e in rank['events']]
    capacity = report['dense_bf16_capacity_tflops'] * 1e12
    worker = job / 'worker'
    telemetry = list(csv.DictReader((worker / 'telemetry.csv').open()))
    controller = json.loads((worker / 'controller.json').read_text())
    counters = Path(controller['byte_counters']['output'])
    byte_rows = [[json.loads(line) for line in (counters / f'gpu{i}/capture.jsonl').read_text().splitlines()]
                 for i in range(6)]
    launch = json.loads((job / 'launch.json').read_text())

    def window(start, end):
        lower, upper = work_bounds(events, start, end)
        per_gpu = []
        for i, uuid in enumerate(launch['uuids']):
            energy = energy_delta([r for r in telemetry if r['uuid'] == uuid], start, end)
            per_gpu.append(dict(gpu=i, **energy, **byte_window(byte_rows[i], start, end)))
        return dict(start=start, end=end, seconds=end-start,
            mfu_lower_percent=100*lower/((end-start)*capacity),
            mfu_upper_percent=100*upper/((end-start)*capacity),
            board_energy_joules=sum(r['energy_joules'] for r in per_gpu), per_gpu=per_gpu)

    fixed = window(low, high)
    contained = [sum(low <= step['start'] and step['end'] <= high for step in r['steps'][1:]) for r in ranks]
    useful = [sum(low <= step['start'] and step['end'] <= high and step['useful_update']
                  for step in r['steps'][1:]) for r in ranks]
    actual = actual_input_coverage(ranks)
    fixed.update(complete_optimizer_cycles_per_rank=contained, nonzero_updates_per_rank=useful,
        minute_windows=[window(low+i*60, low+(i+1)*60) for i in range(10)],
        target_percent=10.,
        actual_input_operations=actual,
        milestone_passed=fixed['mfu_lower_percent'] > 10 and min(contained) > 0 and min(useful) > 0 and actual['qualified'],
        work_accounting='Completed-event lower bound and intersecting-event upper bound; no uniform-phase allocation',
        scope='Useful architecture FLOP estimate; zero-variance groups retained; held-out quality unqualified')
    report.update(objective='GSPO', fixed600=fixed,
        learner_layout='resident raw W4' if plan.get('resident_learner') else 'native CPU FSDP shards',
        rank_results_sha256=[sha(job / f'worker/consumer/run/rank{i}/result.json') for i in range(6)])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write(args.output, summarize(args.closed))

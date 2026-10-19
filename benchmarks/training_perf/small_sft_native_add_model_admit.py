"""Admit one fixed actual-model diagnostic after CPU and corrected-cost gates."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gpu_queue


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    queue = root/'benchmarks/results/training_perf/gpu_queue'
    receipts = [queue/'jobs'/label/'receipt.json' for label in (
        'small-sft70-native-add-model-CPU-20261018-v1',
        'small-sft70-native-add-distinct-readout-CPU-20261018-v1')]
    deadline = time.monotonic()+30
    while not all(p.exists() for p in receipts) and time.monotonic()<deadline:
        time.sleep(.1)
    for p in receipts:
        value = json.loads(p.read_text())
        assert value['exit_code']==0 and value['reason']=='completed' and not value['timed_out']
    cpu = output/'native-add-model-CPU-v1/result.json'
    cost = output/'native_add_distinct_closed_v1.json'
    assert json.loads(cpu.read_text())['passed']
    result = json.loads(cost.read_text())
    assert result['passed'] and len(result['rows'])==4 and all(v['sparse_cost_passed'] for v in result['rows'])
    for row in result['rows']:
        for name in ('dense','mixed'):
            for field in ('event_seconds','wall_seconds'):
                for statistic in ('means','medians'):
                    values = row['costs'][name][field][statistic]
                    assert values['compressed']<=1.01*min(values[k] for k in ('control_before','control_after'))
    job = json.loads(args.template.read_text())
    assert job['label']=='small-sft70-native-add-verify1-20261018-v1'
    assert job['gpus']==list(range(6)) and job['kind']=='performance'
    assert '--verify-cache' in job['command'] and job['command'][job['command'].index('--repeats')+1]=='1'
    evidence = [*receipts,cpu,cost]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
    job['source_sha256'].update(hashes)
    directory = gpu_queue.enqueue(queue,job)
    (args.output/'result.json').write_text(json.dumps(dict(admitted=str(directory),prerequisite_sha256=hashes),indent=2)+'\n')
    print(str(directory),flush=True)

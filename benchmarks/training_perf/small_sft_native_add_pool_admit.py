"""Admit two fixed bounded capability jobs only after the queued CLI gate passes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gpu_queue


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--templates',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    queue = root/'benchmarks/results/training_perf/gpu_queue'
    prerequisite = queue/'jobs/small-sft70-native-add-pool-CLI-20261018-v1/receipt.json'
    deadline = time.monotonic()+20
    while not prerequisite.exists() and time.monotonic()<deadline:
        time.sleep(.1)
    receipt = json.loads(prerequisite.read_text())
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    result = output/'native-add-pool-CLI-v1/result.json'
    assert json.loads(result.read_text())['passed']
    templates = json.loads(args.templates.read_text())
    assert len(templates)==2 and [job['gpus'] for job in templates]==[[0],[2]]
    admitted = []
    for job in templates:
        job['source_sha256'].update({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (prerequisite,result)})
        folder = gpu_queue.enqueue(queue,job)
        admitted.append(dict(label=job['label'],job_directory=str(folder)))
        (args.output/'result.json').write_text(json.dumps(dict(admitted=admitted),indent=2)+'\n')
        print(str(folder),flush=True)

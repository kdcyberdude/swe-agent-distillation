"""Admit the fixed GPU capabilities after the sequenced CPU proof is terminal."""
import argparse
import json
from pathlib import Path
import runpy
import time


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    queue = root/'benchmarks/results/training_perf/gpu_queue/jobs'
    labels = ('small-sft70-native-add-primitive-ready-CPU-20261018-v1',
        'small-sft70-native-add-primitive-CLI-CPU-20261018-v1')
    paths = [queue/label/'receipt.json' for label in labels]
    deadline = time.monotonic()+220
    while not all(path.exists() for path in paths):
        if time.monotonic()>=deadline:
            raise TimeoutError('CPU proof is still nonterminal; no GPU capability admitted')
        time.sleep(.2)
    for path in paths:
        receipt = json.loads(path.read_text())
        assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    script = root/'benchmarks/results/training_perf/small_sft70_20261016/native_add_primitive_prepare_GPU_v1.py'
    runpy.run_path(str(script),run_name='__main__')
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,
        prerequisites=[str(path) for path in paths],
        scope='Admission only after terminal sequenced CPU proof and CLI. GPU capabilities are separately queued with original UUID/resource/error caps; no model, timing, quality or MFU result.'),indent=2)+'\n')

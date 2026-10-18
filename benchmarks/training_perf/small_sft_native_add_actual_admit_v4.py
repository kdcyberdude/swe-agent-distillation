"""Prepare strict CPU closure only after the queued model diagnostic succeeds."""
import argparse
import json
from pathlib import Path
import runpy


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    label = 'small-sft70-native-add-verify1-20261018-v4'
    receipt = json.loads((root/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'receipt.json').read_text())
    admitted = receipt.get('exit_code')==0 and receipt['reason']=='completed' and not receipt['timed_out']
    if admitted:
        runpy.run_path(str(output/'native_add_prepare_actual_readout_v4.py'),run_name='__main__')
    (args.output/'result.json').write_text(json.dumps(dict(admitted=admitted,GPU_receipt=receipt,
        scope='Admission only. A failed/rejected model diagnostic stays unqualified and receives no CPU closure or model retry. Success enqueues original exact-input SHA/945-FP32/400-state/eight-store/memory/source verification. No performance, quality or MFU qualification.'),indent=2)+'\n')

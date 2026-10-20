"""Run only the pinned three-phase native MTP2/q3 model-witness CPU closure."""
import argparse
import json
import os
from pathlib import Path
import runpy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    root = Path(__file__).resolve().parents[2]
    prep = root/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/MTP2_M32_query3_v502_cache'
    args.output.mkdir(exist_ok=False)
    runpy.run_path(str(prep/'close_model.py'),run_name='__main__')
    result = json.loads((prep/'closed_audit_v502_cache.json').read_text())
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,
        model_witness_passed=result['witness_passed'],task_accuracy_qualified=False,
        serving_trial_admitted=False),indent=2)+'\n')

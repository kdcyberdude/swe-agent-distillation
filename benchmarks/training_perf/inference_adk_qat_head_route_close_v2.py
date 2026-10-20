"""Run the fixed independent native FP32-head joint-witness closure."""
import argparse
import json
import os
from pathlib import Path
import runpy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    root = Path(__file__).resolve().parents[2]
    script = root / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/head_FP32_native_MTP2_v778/close.py'
    args.output.mkdir(parents=True, exist_ok=True)
    result = runpy.run_path(str(script), run_name='__main__')['combined']
    (args.output / 'completion.json').write_text(json.dumps(dict(independent_audit_complete=True,
        joint_native_FP32_head_MTP2_M32_passed=result['joint_MTP2_M32_witness_passed'],
        task_accuracy_qualified=False, serving_trial_admitted=False), indent=2) + '\n')

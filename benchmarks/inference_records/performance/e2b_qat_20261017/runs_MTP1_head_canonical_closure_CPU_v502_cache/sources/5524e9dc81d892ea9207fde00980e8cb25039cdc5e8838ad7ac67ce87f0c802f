"""Run only the pinned current one-draft paired-witness CPU closure."""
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
    script = root/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/close_MTP1_head_canonical_route_v502_cache.py'
    args.output.mkdir(exist_ok=False)
    namespace = runpy.run_path(str(script),run_name='__main__')
    result = namespace['combined']
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,
        joint_MTP1_M32_witness_passed=result['joint_MTP1_M32_witness_passed'],
        task_accuracy_qualified=False,serving_trial_admitted=False),indent=2)+'\n')

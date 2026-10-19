"""Run the unchanged nine-case mixed-graph gate with deterministic offline scheduling."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_qat_attention_probe import run
import inference_adk_qat_mixed_full_witness as mixed


def validate_inproc(result):
    if any(result[name]['engine_core_client'] != 'InprocClient' for name in ('control', 'candidate')):
        raise ValueError('Require actual native in-process engine clients in both phases')
    return mixed.compare_phases(result['control'], result['candidate'])


def worker(capture, reference, output):
    # The original phase subprocesses inherit this before importing vLLM.
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    mixed.worker(capture, reference, output)
    result = json.loads((output/'results.json').read_text())
    comparison = validate_inproc(result)
    assert comparison['passed'] and result['passed']
    result.update(in_process_engine_verified=True, task_quality_qualified=False,
        scope='Controlled offline in-process engine scheduling in both phases, verified by actual InprocClient '
            'instances. No batch-invariance mode or attention/GEMM/precision/sampling change. '+result['scope'])
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)

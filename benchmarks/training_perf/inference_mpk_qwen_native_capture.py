"""Queue-only entry for immutable native trained-MTP input capture."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = args.spec.resolve()
    if not path.is_relative_to(ART) or hashlib.sha256(path.read_bytes()).hexdigest() != args.spec_sha256:
        raise ValueError('Immutable artifact spec required')
    spec = json.loads(path.read_text())
    bundle = Path(spec['bundle']).resolve()
    controller = bundle / 'controller.py'
    if path != bundle / 'spec.json' or not bundle.is_relative_to(ART):
        raise ValueError('Private native capture bundle required')
    if hashlib.sha256(controller.read_bytes()).hexdigest() != spec['source_sha256'][str(controller)]:
        raise ValueError('Controller source changed')
    sys.path.insert(0, str(bundle))
    module_spec = importlib.util.spec_from_file_location('admitted_qwen_native_capture', controller)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    checked, _ = module.read_spec(path, args.spec_sha256)
    if args.check:
        assert all(name not in sys.modules for name in ('torch', 'vllm', 'mirage'))
        print(json.dumps({'passed': True, 'source_pins': len(checked['source_sha256']), 'GPU_calls': 0, 'model_imports': 0, 'queue_admission': False}))
        return
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / checked['queue_label']
    job = json.loads((jobdir / 'job.json').read_text())
    if job['label'] != checked['queue_label'] or job['gpus'] != list(range(6)) or os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != module.PHYSICAL or Path(os.environ.get('TMPDIR', '')).resolve() != (jobdir / 'tmp').resolve():
        raise PermissionError('Existing exclusive six-GPU queue admission required')
    os.environ['ADK_MPK_ADMITTED'] = checked['queue_label']
    module.outer(args)


if __name__ == '__main__':
    main()

"""Maintained queue entry for one frozen captured-input GELU screen."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
ROOT = Path(__file__).resolve().parents[2]
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True); parser.add_argument('--check', action='store_true')
    args = parser.parse_args(); path = args.spec.resolve()
    if not path.is_relative_to(ART) or hashlib.sha256(path.read_bytes()).hexdigest() != args.spec_sha256:
        raise ValueError('Frozen private GELU spec required')
    spec = json.loads(path.read_text()); controller = path.parent / 'outer.py'
    if hashlib.sha256(controller.read_bytes()).hexdigest() != spec['source_sha256'][str(controller)]:
        raise ValueError('Frozen GELU controller changed')
    sys.path.insert(0, str(path.parent))
    source = importlib.util.spec_from_file_location('admitted_e2b_compiled_gelu', controller)
    module = importlib.util.module_from_spec(source); source.loader.exec_module(module)
    module.validate(path, args.spec_sha256)
    if args.check:
        if any(name in sys.modules for name in ('torch', 'mirage', 'vllm')): raise ValueError('CPU spec check imported device modules')
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), CUDA_calls=0)))
        return
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / spec['label']
    job = json.loads((jobdir / 'job.json').read_text())
    if job['label'] != spec['label'] or job['gpus'] != [1] or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID or Path(os.environ.get('TMPDIR', '')).resolve() != (jobdir / 'tmp').resolve():
        raise PermissionError('Primary bounded GPU1 queue dispatch required')
    module.run(path, args.spec_sha256)


if __name__ == '__main__': main()

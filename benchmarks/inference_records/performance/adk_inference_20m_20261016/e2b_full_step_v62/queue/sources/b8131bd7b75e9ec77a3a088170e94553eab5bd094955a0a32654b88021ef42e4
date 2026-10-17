"""Primary queue entry for a frozen E2B full-model integration diagnostic."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = args.spec.resolve()
    if not path.is_relative_to('/alex/gemma_swe_artifacts/adk_inference_20m_20261016') or hashlib.sha256(path.read_bytes()).hexdigest() != args.spec_sha256:
        raise ValueError('Frozen private full-step spec required')
    spec = json.loads(path.read_text())
    controller = path.parent / 'run.py'
    if Path(spec['bundle']) != path.parent or hashlib.sha256(controller.read_bytes()).hexdigest() != spec['source_sha256'][str(controller)]:
        raise ValueError('Frozen full-step controller required')
    sys.path.insert(0, str(path.parent))
    loader = importlib.util.spec_from_file_location('e2b_full_step_controller', controller)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    spec = module.read_spec(path, args.spec_sha256)
    if args.check:
        if any(name in sys.modules for name in ('torch', 'vllm', 'mirage')):
            raise ValueError('CPU validation imported device modules')
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), CUDA_calls=0)))
    else:
        module.outer(spec, path, args.spec_sha256)


if __name__ == '__main__':
    main()

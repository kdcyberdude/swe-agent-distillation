"""Primary queue entry for the frozen native-only E2B boundary diagnostic."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import hashlib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = args.spec.resolve()
    if not path.is_relative_to('/alex/gemma_swe_artifacts/adk_inference_20m_20261016') or hashlib.sha256(path.read_bytes()).hexdigest() != args.spec_sha256:
        raise ValueError('Frozen private native-boundary spec required')
    data = json.loads(path.read_text())
    if path.parent != Path(data['bundle']) or data['source_sha256'].get(str(path.parent / 'run.py')) != hashlib.sha256((path.parent / 'run.py').read_bytes()).hexdigest():
        raise ValueError('Pinned private controller required')
    sys.path.insert(0, str(path.parent))
    module_spec = importlib.util.spec_from_file_location('native_boundary_dispatch', path.parent / 'run.py')
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    spec = module.read_spec(path, args.spec_sha256)
    if args.check:
        print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), GPU_calls=0)))
    else:
        module.outer(spec, path, args.spec_sha256)


if __name__ == '__main__': main()

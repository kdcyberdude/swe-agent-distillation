"""Verify exact final pilot inputs before the retained strict cost closure."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('control','pair','bracket'),required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    manifest = json.loads((output/f'compressed_MLP_scratch_{args.phase}_inputs_v1.json').read_text())
    expected_states = dict(control=6,pair=12,bracket=18)[args.phase]
    assert sum(Path(name).name.endswith('.training-state.safetensors') for name in manifest['files'])==expected_states
    for name,expected in manifest['files'].items():
        digest = hashlib.sha256()
        with Path(name).open('rb') as stream:
            while block := stream.read(2**20):digest.update(block)
        assert digest.hexdigest()==expected,name
    runpy.run_path(str(output/f'compressed_MLP_scratch_{args.phase}_close_v1.py'),run_name='__main__')

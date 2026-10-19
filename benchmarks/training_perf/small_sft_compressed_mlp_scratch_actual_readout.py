"""Run the pinned strict actual-update closer after its GPU receipt completes."""
from pathlib import Path
import hashlib
import json
import runpy


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    manifest = json.loads((output/'compressed_MLP_scratch_actual_inputs_v1.json').read_text())
    assert manifest['GPU_label']=='small-sft70-compressed-MLP-scratch-verify1-20261018-v1'
    assert sum(Path(name).name.endswith('.training-state.safetensors') for name in manifest['files'])==6
    for name,expected in manifest['files'].items():
        digest = hashlib.sha256()
        with Path(name).open('rb') as stream:
            while block := stream.read(2**20):digest.update(block)
        assert digest.hexdigest()==expected,name
    runpy.run_path(str(output/'compressed_MLP_scratch_actual_close_v1.py'),run_name='__main__')

"""Close an actual update only from a byte-verified compact input manifest."""
import hashlib
import json
from pathlib import Path
import runpy


if __name__=='__main__':
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    manifest = json.loads((output/'compressed_pool_actual_inputs_v2.json').read_text())
    assert manifest['GPU_label']=='small-sft70-compressed-pool-verify1-20261018-v2'
    assert sum(Path(n).name.endswith('.training-state.safetensors') for n in manifest['files'])==6
    for name, expected in manifest['files'].items():
        digest = hashlib.sha256()
        with Path(name).open('rb') as stream:
            while block := stream.read(2**20):
                digest.update(block)
        assert digest.hexdigest()==expected, name
    runpy.run_path(str(output/'compressed_pool_actual_close_v2.py'), run_name='__main__')

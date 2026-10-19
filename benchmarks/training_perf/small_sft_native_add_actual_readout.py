"""Verify exact completed native-add diagnostic files before CPU qualification."""
import hashlib
import json
from pathlib import Path
import runpy


if __name__=='__main__':
    output = Path(__file__).resolve().parents[1]/'results/training_perf/small_sft70_20261016'
    manifest = json.loads((output/'native_add_actual_inputs_v2.json').read_text())
    for name,digest in manifest['files'].items():
        actual = hashlib.sha256()
        with Path(name).open('rb') as stream:
            while chunk:=stream.read(2**20):actual.update(chunk)
        assert actual.hexdigest()==digest,name
    runpy.run_path(str(output/'native_add_actual_close_v2.py'),run_name='__main__')

"""Explicit-chip metadata only; no workload, CUDA context or PM collector."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).parent
NCU = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu')
OUT = HERE / 'pcie-counter-discovery-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Explicit AD102/GB202 chip metadata query only; no application, CUDA context or PM capture. Metric enumeration alone does not prove device admission or one-pass scheduling.', 'ncu': str(NCU), 'entry_sha256': sha(NCU), 'executable_sha256': sha(NCU.parent / 'target/linux-desktop-glibc_2_11_3-x64/ncu'), 'version': subprocess.check_output([str(NCU), '--version'], text=True), 'queries': []}
    for chip in ('ad102', 'gb202'):
        for collection in ('pmsampling', 'profiling'):
            command = [str(NCU), '--query-metrics', '--chips', chip, '--query-metrics-collection', collection, '--query-metrics-mode', 'base', '--csv']
            began = time.monotonic()
            completed = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
            path = OUT / (chip + '-' + collection + '-base.csv')
            path.write_text(completed.stdout)
            error_path = OUT / (chip + '-' + collection + '-stderr.txt'); error_path.write_text(completed.stderr)
            rows = list(csv.DictReader(io.StringIO(completed.stdout))) if completed.returncode == 0 else []
            relevant = [row for row in rows if any(word in row.get('Metric name', '').lower() for word in ('pcie', 'pci', 'sysmem', 'nvl'))]
            result['queries'].append({'chip': chip, 'collection': collection, 'command': command, 'exit_code': completed.returncode, 'elapsed_seconds': time.monotonic() - began, 'total_base_metrics': len(rows), 'relevant_metrics': relevant, 'CSV_path': str(path), 'CSV_sha256': sha(path), 'stderr_path': str(error_path), 'stderr_sha256': sha(error_path)})
    with (OUT / 'provenance.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({q['chip'] + '/' + q['collection']: {'rows': q['total_base_metrics'], 'relevant': q['relevant_metrics']} for q in result['queries']}))


if __name__ == '__main__':
    main()

"""Retain the completed V331 run and its single V332 CPU closure."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent


if __name__ == '__main__':
    helper = runpy.run_path(str(HERE / 'close_mtp4_positions_v280.py'))
    read, sha, copy = (helper[name] for name in ('read', 'sha', 'copy'))
    prep = HERE / 'mtp4_M32_mem200_state14_v331'
    receipts = []
    for recipe, record in (
        (prep / 'job.json', BASE / 'runs_MTP4_M32_host_capacity_GPU_v331'),
        (prep / 'closure_job_v332.json', BASE / 'runs_MTP4_M32_host_capacity_CPU_v332'),
    ):
        manifest = read(recipe)
        queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
        receipt, launch = read(queue / 'receipt.json'), read(queue / 'launch.json')
        assert read(queue / 'job.json') == manifest
        assert launch['source_sha256'] == manifest['source_sha256']
        record.mkdir(exist_ok=True)
        pairs = [(queue / name, record / name) for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
        pairs += [(path, record / 'source_snapshots' / path.relative_to(queue / 'sources'))
                  for path in (queue / 'sources').rglob('*') if path.is_file()]
        pairs += [(path, record / 'worker' / path.relative_to(queue / 'worker'))
                  for path in (queue / 'worker').rglob('*') if path.is_file()]
        files = []
        for source, target in pairs:
            copy(source, target)
            files.append(dict(source=str(source), copy=str(target),
                              bytes=target.stat().st_size, sha256=sha(target)))
        assert all(sha(record / 'source_snapshots' / digest) == digest
                   for digest in set(manifest['source_sha256'].values()))
        result = dict(retention_passed=True, original_receipt=receipt,
                      source_pins=len(manifest['source_sha256']), files=files,
                      retention_source_sha256=sha(Path(__file__)),
                      scope='One final queue/source/worker retention pass. Original failures and '
                            'partial reports remain preserved; no inference or promotion.')
        with (record / 'retention_v334.json').open('x') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
        receipts.append(dict(label=manifest['label'], exit_code=receipt['exit_code'],
                             source_pins=result['source_pins'], files=len(files)))
    print(json.dumps(dict(retained=receipts)))

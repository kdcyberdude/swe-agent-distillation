"""Read actual PP6 GPU owners during an owned active quality shard."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
import inference_adk_31b_cast_policy_prefix as policy


def capture(shard, offset, version):
    label = f'adk-31b-cast-quality-shard{shard:02d}-offset{offset:03d}-20261018-{version}'
    state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
    if label not in state['running']:
        print(json.dumps(dict(captured=False, reason='Specific shard is not running'))); return
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    location = job/'worker/campaign_location.json'
    if not location.exists():
        print(json.dumps(dict(captured=False, reason='Model campaign has not started'))); return
    run = Path(json.loads(location.read_text())['directory'])
    if not (run/'quality_shard/progress.json').exists():
        print(json.dumps(dict(captured=False, reason='No completed model reply yet'))); return
    path = run/'quality_shard/actual_workers.json'
    if path.exists():
        print(json.dumps(dict(captured=True, already_present=True))); return
    spec_path = HERE/f'cast_quality_shard{shard:02d}_offset{offset:03d}_{version}_spec.json'; spec = json.loads(spec_path.read_text())
    manifest = json.loads((job/'job.json').read_text()); helper = policy.base.replay.diagnostic.canary.target.partition.original.pipeline.b1
    assert sha(Path(helper.__file__)) == manifest['source_sha256'][str(Path(helper.__file__))]
    rows = helper.actual_workers(spec['serving_gpu_uuids'])
    for row in rows:
        if not (Path('/proc')/str(row['pid'])).exists():
            raise ProcessLookupError('Worker exited during the live owner snapshot')
    save(path, dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), label=label, workers=rows,
        helper_sha256=sha(Path(helper.__file__)), source_sha256=sha(Path(__file__).resolve()), scope='Read-only actual live PP rank/UUID/PID verification during this owned model shard. GPU6 is filtered out. No worker or imported source changes.'))
    print(json.dumps(dict(captured=True, actual_native_workers=len(rows))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--shard', type=int, required=True); parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--version', choices=('v1','v2','v3'), default='v3')
    args = parser.parse_args(); capture(args.shard, args.offset, args.version)

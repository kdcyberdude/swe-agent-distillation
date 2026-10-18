"""Plan or remove exact generated checkpoints from four rejected SFT routes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue'
RUNS = ('uniform15360-candidate6-v1','uniform15360-verify1-v1',
        'layer-rows-candidate6-v1','layer-rows-verify1-v1',
        'peer-pipeline-candidate6-v1','peer-pipeline-verify1-v1',
        'async-peer-forward-candidate6-v1','async-peer-forward-verify1-v1')
CLOSED = ('uniform_rows_pair_closed_v1.json','layer_rows_pilot6_closed_v1.json',
          'peer_pipeline_pair_closed_v1.json','async_peer_forward_pair_closed_v1.json')


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):value.update(block)
    return value.hexdigest()


def validate(root,files,protected):
    accepted = []
    seen = set()
    for entry in files:
        if entry['run'] not in RUNS or not re.fullmatch(r'rank[0-5]\.training-state\.safetensors',entry['name']):
            raise ValueError('Checkpoint is outside the declared rejected cohorts')
        path = root/entry['run']/entry['name']
        resolved = path.resolve()
        if resolved != root.resolve()/entry['run']/entry['name'] or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('Checkpoint must be a regular file at its original path')
        if path.is_symlink() or resolved in seen:
            raise ValueError('Symlink or duplicate checkpoint')
        seen.add(resolved)
        if any(resolved==p or resolved.is_relative_to(p) for p in protected):
            raise ValueError('Checkpoint is an active or pending input: '+str(path))
        before = path.stat()
        if before.st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
            raise ValueError('Checkpoint changed since the deletion plan: '+str(path))
        accepted.append((path,before))
    return accepted


def protected_inputs():
    status = json.loads((QUEUE/'status.json').read_text())
    if status['paused'] or not Path('/proc',str(status['daemon_pid'])).exists():
        raise ValueError('Live unpaused allocator required')
    labels = set(status['running']+status['pending']+status['orphaned_jobs'])
    for directory in ('ready','held'):
        for path in (QUEUE/directory).glob('*.json'):
            job = json.loads(path.read_text())
            if 'label' in job:labels.add(job['label'])
    paths = set()
    for label in labels:
        job = json.loads((QUEUE/'jobs'/label/'job.json').read_text())
        paths.update(Path(name).resolve() for name in job['source_sha256'])
        paths.update(Path(value).resolve() for value in job['command'] if value.startswith('/'))
    physical = str(OUTPUT.resolve())+'/'
    for process in Path('/proc').glob('[0-9]*'):
        for descriptor in (process/'fd').glob('*'):
            try:
                name = os.readlink(descriptor)
                if name.startswith(physical):paths.add(Path(name.removesuffix(' (deleted)')))
            except OSError:pass
        try:
            for line in (process/'maps').read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields)==6 and fields[-1].startswith(physical):paths.add(Path(fields[-1].removesuffix(' (deleted)')))
        except OSError:pass
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--delete-plan',type=Path)
    parser.add_argument('--source-checkpoint')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.delete_plan is None:
        evidence = {}
        for name in CLOSED:
            path = OUTPUT/name;row = json.loads(path.read_text())
            assert row['passed'] and row['time_reduction_fraction']<0
            evidence[name] = sha(path)
        files = []
        for run in RUNS:
            for rank in range(6):
                path = OUTPUT/run/f'rank{rank}.training-state.safetensors'
                assert path.is_file() and not path.is_symlink() and path.stat().st_size<64*2**20
                files.append(dict(run=run,name=path.name,bytes=path.stat().st_size,sha256=sha(path)))
        validate(OUTPUT,files,protected_inputs())
        result = dict(plan_only=True,files=files,logical_bytes=sum(row['bytes'] for row in files),evidence_sha256=evidence,
            scope='Generated adapter/Adam checkpoint binaries from completed rejected candidates. Measurement JSON, gradients, controls, promoted checkpoints, base models and source snapshots are excluded.')
        (args.output/'plan.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        assert args.source_checkpoint and re.fullmatch('[0-9a-f]{40}',args.source_checkpoint)
        preserved = subprocess.check_output(['git','show',args.source_checkpoint+':benchmarks/training_perf/small_sft_checkpoint_cleanup.py'],cwd=ROOT)
        assert hashlib.sha256(preserved).hexdigest()==sha(Path(__file__))
        plan = json.loads(args.delete_plan.read_text())
        for name,digest in plan['evidence_sha256'].items():assert name in CLOSED and sha(OUTPUT/name)==digest
        accepted = validate(OUTPUT,plan['files'],protected_inputs())
        result = dict(complete=False,source_checkpoint=args.source_checkpoint,plan_sha256=sha(args.delete_plan),deleted=[],logical_bytes_unlinked=0)
        receipt = args.output/'receipt.json'
        receipt.write_text(json.dumps(result,indent=2)+'\n')
        for path,before in accepted:
            protected = protected_inputs()
            assert not any(path.resolve()==p or path.resolve().is_relative_to(p) for p in protected)
            now = path.stat()
            assert (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns,now.st_ctime_ns)==(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
            path.unlink()
            result['deleted'].append(str(path));result['logical_bytes_unlinked']+=before.st_size
            receipt.write_text(json.dumps(result,indent=2)+'\n')
        result['complete'] = True
        receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('files','deleted')}),flush=True)

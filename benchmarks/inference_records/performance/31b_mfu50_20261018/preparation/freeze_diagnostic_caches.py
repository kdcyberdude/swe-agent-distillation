"""Copy two closed native caches into immutable, hash-bound diagnostic seeds."""
import hashlib
import json
from pathlib import Path
import subprocess

from inspect_closed_compiler_caches import ARTIFACT,CASES

HERE=Path(__file__).resolve().parent
SEEDS={
    'failed':('heterogeneous_failed','adk-31b-native1k-natural-canary-20261018-v1'),
    'passed':('heterogeneous_passed','adk-31b-prefix-replay-heterogeneous-20261018-v1'),
}

COPY=r'''
import hashlib,json,pathlib,shutil
source=pathlib.Path('/source');destination=pathlib.Path('/destination');rows=[]
for kind in ('vllm','triton','cuda'):
    root=source/kind
    if not root.exists():continue
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError('Refuse symlinked diagnostic cache input')
        if not path.is_file():continue
        relative=pathlib.Path('cache')/path.relative_to(source);target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True);target.parent.chmod(0o755)
        shutil.copyfile(path,target);target.chmod(0o644)
        digest=hashlib.sha256()
        with target.open('rb') as stream:
            while block:=stream.read(1024*1024):digest.update(block)
        rows.append(dict(relative=str(relative),bytes=target.stat().st_size,sha256=digest.hexdigest()))
        if sum(r['bytes'] for r in rows)>4*1024**3:raise ValueError('Diagnostic cache copy exceeds prospective4GiB bound')
print(json.dumps(rows))
'''


def main():
    base=ARTIFACT/'cache_replay_seeds_v1';base.mkdir(exist_ok=False);reports={}
    for name,(case,label) in SEEDS.items():
        job=HERE.parents[4]/'results/training_perf/gpu_queue/jobs'/label
        # Resolve from the known repository root rather than traversing data.
        job=Path(__file__).resolve().parents[5]/'benchmarks/results/training_perf/gpu_queue/jobs'/label
        receipt=job/'receipt.json';closed=json.loads(receipt.read_text());assert not closed['timed_out'] and closed['reason']=='completed'
        spec=json.loads((HERE/'prefix_replay_heterogeneous_spec_v1.json').read_text());destination=base/name;destination.mkdir()
        command=['docker','run','--rm','-i','--read-only','--network','none','--cpus','1','--memory','256m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
            '--mount','type=bind,source='+str(ARTIFACT/CASES[case]/'cache')+',target=/source,readonly',
            '--mount','type=bind,source='+str(destination)+',target=/destination',
            '--entrypoint','/opt/adk/bin/python',spec['image'],'-']
        result=subprocess.run(command,input=COPY,capture_output=True,text=True,timeout=90);assert result.returncode==0,result.stderr;rows=json.loads(result.stdout)
        assert rows and all(r['relative'].startswith(('cache/vllm/','cache/triton/','cache/cuda/')) for r in rows)
        manifest=dict(image_id=spec['image_id'],pp_layer_partition=spec['pp_layer_partition'],source_case=case,source_run=str(ARTIFACT/CASES[case]),
            closed_receipt=str(receipt),closed_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),files=rows,
            scope='Native compiler/driver cache seed for causal diagnosis only. Failed and passed source runs are both intentionally retained. No quality/performance promotion; no weights, credentials, HF cache or original source modification.')
        path=destination/'manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n')
        reports[name]=dict(directory=str(destination),manifest=str(path),manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files=len(rows),bytes=sum(r['bytes'] for r in rows))
    output=HERE/'diagnostic_cache_seeds_CPU_v1.json';output.write_text(json.dumps(dict(CPU_only=True,source_caches_read_only=True,model_startups=0,files_executed=0,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=reports),indent=2)+'\n');print(json.dumps(reports,indent=2))


if __name__=='__main__':main()

"""Read only this task's closed vLLM compiler caches in a CPU-only container."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent;ARTIFACT=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')
CASES={
    'heterogeneous_failed':'budget_natural_canary_v1/runs/20261018T054102Z-591d46aa',
    'heterogeneous_passed':'prefix_replay_heterogeneous_v1/runs/20261018T062206Z-08780062',
    'original_831_standalone_passed':'partition_quality_original_v1/runs/20261018T060016Z-f93bc176',
    'original_prefix_340_failed':'prefix_replay_original_v1/runs/20261018T062811Z-d5c9b5cf',
}

# No imports from a cache, unpickling, executable loading, model invocation,
# host device mounts or host changes. These caches were created by this task's
# now-closed Docker workers and are owned by container root.
READER=r'''
import collections,hashlib,json,pathlib,re
report={}
for root in sorted(pathlib.Path('/').glob('case[0-9]')):
    files=[]
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.is_symlink():continue
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            while block:=stream.read(1024*1024):digest.update(block)
        row=dict(relative=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=digest.hexdigest())
        if path.suffix=='.json' and path.stat().st_size<1024*1024:
            try:row['JSON']=json.loads(path.read_text())
            except (UnicodeDecodeError,json.JSONDecodeError):pass
        if path.suffix=='.py' and path.stat().st_size<4*1024*1024:
            source=path.read_text();lines=source.splitlines()
            # Ignore provenance comments and root cache paths for a separate
            # code-equivalence diagnostic. Exact file hashes remain above.
            normalized='\n'.join(line for line in lines if not line.lstrip().startswith('#'))
            normalized=re.sub(r"/kaggle/working/[A-Za-z0-9_./-]+",'<RUN_PATH>',normalized)
            row['normalized_python_sha256']=hashlib.sha256(normalized.encode()).hexdigest()
            row['launch_lines']=[line.strip() for line in lines if any(token in line for token in ('extern_kernels.','num_warps','BLOCK_M','BLOCK_N','BLOCK_K','ALLOW_TF32','NUM_SMS','async_compile.'))]
        files.append(row)
    report[root.name]=dict(files=files,total_bytes=sum(row['bytes'] for row in files),extensions=dict(collections.Counter(pathlib.Path(row['relative']).suffix for row in files)))
print(json.dumps(report))
'''


def main():
    command=['docker','run','--rm','-i','--read-only','--network','none','--cpus','1','--memory','512m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONDONTWRITEBYTECODE=1']
    for index,relative in enumerate(CASES.values()):command+=['-v',str(ARTIFACT/relative/'cache/vllm')+f':/case{index}:ro']
    command+=['--entrypoint','/opt/adk/bin/python','gemma-swe-adk-perf:0.30.0-split-v1','-']
    start=time.monotonic();result=subprocess.run(command,input=READER,text=True,capture_output=True,timeout=90)
    if result.returncode:raise RuntimeError(result.stderr)
    raw=json.loads(result.stdout);report={name:raw['case'+str(i)] for i,name in enumerate(CASES)}
    output=ARTIFACT/'compiler_inventory_v1';output.mkdir(exist_ok=False);path=output/'closed_caches.json';path.write_text(json.dumps(report,indent=2)+'\n')
    metadata=dict(CPU_only=True,read_only_container=True,host_device_mounts=0,model_startups=0,cache_files_executed=0,wall_seconds=time.monotonic()-start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runtime_inventory=str(path),runtime_inventory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        cases={name:dict(directory=str(ARTIFACT/CASES[name]/'cache/vllm'),files=len(value['files']),bytes=value['total_bytes'],extensions=value['extensions']) for name,value in report.items()},
        scope='Closed task-generated vLLM caches only. Exact bytes are hashed; Python is normalized separately for provenance/path-only differences. Code/hash equivalence alone does not prove numerical/quality equivalence or identify a root cause.')
    receipt=HERE/'closed_compiler_cache_inventory_CPU_v1.json';receipt.write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()

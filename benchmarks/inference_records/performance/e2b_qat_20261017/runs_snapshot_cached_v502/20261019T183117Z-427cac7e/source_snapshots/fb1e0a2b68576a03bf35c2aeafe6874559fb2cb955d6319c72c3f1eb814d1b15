"""Use the existing native two-fork stage witness with the frozen cache-enabled parent."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from inference_adk_setup_profile import IMAGE, sha, write


def run(spec, output):
    assert all(sha(p) == h for p,h in spec['source_sha256'].items())
    assert all(sha(Path(spec['prepared'])/name) == h for name,h in spec['prepared_sources_sha256'].items())
    assert sha(Path(spec['cache'])/'manifest.json') == spec['cache_manifest_sha256']
    output.mkdir(parents=True, exist_ok=False)
    work=Path(spec['work']);assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(mode=0o777);work.chmod(0o777)
    temporary=work/'tmp';temporary.mkdir(mode=0o777);temporary.chmod(0o777)
    root=Path(__file__).resolve().parents[2];name=f'e2b-cached-preload-{os.getpid()}'
    argv=['docker','run','--rm','--name',name,'--pull=never','--runtime=runc','--network=none',
        '--read-only','--cap-drop=ALL','--user=0:0','--cpus=2','--memory=6g','--memory-swap=6g','--pids-limit=128',
        '--cpuset-cpus='+','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',
        '-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/kaggle/working/tmp',
        '--mount',f'type=bind,src={root/"data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount',f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
        '--mount',f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
        '--mount',f'type=bind,src={spec["cache"]},dst=/native-snapshot-cache,readonly',
        '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount',f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount',f'type=bind,src={work},dst=/kaggle/working','--entrypoint=/opt/adk/bin/python',IMAGE,
        '-B','/code/inference_adk_setup_stage_witness.py','--inside','--plan','/plan.json','--output','/kaggle/working']
    write(output/'launch.json',dict(command=argv));begin=time.monotonic()
    try:
        with (output/'witness.log').open('x') as log:
            result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=180)
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
    write(output/'completion.json',dict(passed=result.returncode==0,exit_code=result.returncode,
        seconds=time.monotonic()-begin,work=str(work)));result.check_returncode()
    elapsed=time.monotonic()-begin
    assert elapsed < 120, 'Complete witness must bound parent readiness below120seconds'
    witness=json.loads((work/'witness.json').read_text());assert witness['passed']
    hits=[]
    for i in range(2):
        for line in (work/f'child{i}/setup.log').read_text().splitlines():
            if not line.startswith('{'):continue
            row=json.loads(line)
            if row.get('type')=='native_snapshot_copy':hits.append(row)
    assert len(hits)==2 and all(r['event']=='private_copy' and r['manifest_sha256']==spec['cache_manifest_sha256'] for r in hits)
    write(output/'cache_witness.json',dict(passed=True,hits=hits,parent_witness=witness,
        parent_ready_upper_bound_seconds=elapsed,parent_ready_limit_seconds=120,
        scope='Actual frozen cache-enabled preload plus two private async setup forks, serving UID0/GID0. '
              'No model/actor/grader, arithmetic, quality or MFU claim.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)

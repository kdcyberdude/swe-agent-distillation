"""Default-off terminal binder; root runs after granting archive/output reads."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import signal
import sys

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v2 as r


def bind(job, manifest, admitted_plan, host_work):
    r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES')
        and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
        'Root-authorized CPU44/math1 terminal binding only')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(180)
    prep=r.read(r.PREP)
    operation=dict(job=str(Path(job).resolve()),manifest=str(Path(manifest).resolve()),admitted_plan=str(Path(admitted_plan).resolve()))
    plan, queued, launch, receipt, summary=r.outer(operation)
    r.require(set(host_work)=={'path','sha256'} and r.sha(host_work['path'])==host_work['sha256'], 'Actual root host-assessment pin')
    for arm in r.ARMS:
        path=r.PAIR/'worker'/arm
        child=r.read(path/'receipt.json')
        r.require(child['exit_code']==0 and not (path/'quality.json').exists(), 'Both complete performance-only arms')
        required=['launch.json','receipt.json','config.json','checkpoint-conditioning.json','result.json','adapters.full.safetensors']
        required += [f'{prefix}{rank}{suffix}' for rank in range(6) for prefix,suffix in (
            ('rank','.json'),('rank','.boot.json'),('rank','.training-state.json'),('rank','.training-state.safetensors'),
            ('rank','.gradients.safetensors'),('lease-startup-rank','.json'),('packed-retention-rank','.json'))]
        if arm=='candidate': required += [f'row-only-initializer-rank{rank}.json' for rank in range(6)]
        r.require(all((path/name).is_file() for name in required), 'Actual six-rank trajectory/lease/Adam/export artifacts')
    outputs={str(p):r.sha(p) for p in r.PAIR.rglob('*') if p.is_file() and r.PAIR/'sources' not in p.parents}
    sources={**prep['source_sha256'],str(r.PREP):r.sha(r.PREP),**queued['source_sha256'],
        str(Path(manifest).resolve()):r.sha(manifest),host_work['path']:host_work['sha256'],
        **{p:d for p,d in outputs.items() if Path(p).suffix=='.json'}}
    for path,digest in sources.items(): r.require(r.sha(path)==digest, 'Actual bound source/metadata changed: '+path)
    bound={**prep,'bound_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sources,
        'operation':operation,'actual_outputs':outputs,'concurrent_host_work':host_work}
    r.write(r.BOUND,bound)
    manifest=r.read(r.HERE/(r.STEM+'manifest-preparation-'+r.VERSION+'.json'))
    manifest['source_sha256']={**sources,str(r.BOUND):r.sha(r.BOUND)}
    manifest['hold_reason']='Actual terminal outputs bound; root CPU source/resource/isolation admission still required.'
    target=r.HERE/(r.STEM+'manifest-bound-preparation-'+r.VERSION+'.json');r.write(target,manifest)
    signal.alarm(0)
    print(r.BOUND)


def main():
    p=argparse.ArgumentParser();p.add_argument('--bind',action='store_true')
    p.add_argument('--job',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--admitted-plan',type=Path);p.add_argument('--host-work',type=Path)
    a=p.parse_args()
    if not a.bind:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    r.require(a.job and a.manifest and a.admitted_plan and a.host_work,'Exact actual operation/root host evidence')
    bind(a.job,a.manifest,a.admitted_plan,dict(path=str(a.host_work.resolve()),sha256=r.sha(a.host_work)))


if __name__=='__main__':main()

"""Bind retained closed actual outputs; never dispatch or run a GPU job."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import sft31_row_only_cached6_pair_readout_resume_20261009_v1 as reader


def bind(job, manifest, admitted_plan, host_work):
    r=reader;prep=r.read(r.PREP)
    operation={'job':str(job),'manifest':str(manifest),'admitted_plan':str(admitted_plan)}
    plan,mf,launch,receipt,summary=r.outer(operation)
    for arm in r.ARMS:
        path=r.PAIR/'worker'/arm
        child=r.read(path/'receipt.json')
        r.require(child['exit_code']==0 and child['mode']==arm and child['finished_utc'], 'Actual closed original child required before CPU binding')
        for name in ('result.json','quality.json','adapters.full.safetensors',*[f'{prefix}{rank}{suffix}' for rank in range(6) for prefix,suffix in
                    (('lease-startup-rank','.json'),('packed-retention-rank','.json'),('rank','.json'),('rank','.boot.json'),('rank','.training-state.json'),('rank','.training-state.safetensors'),('rank','.gradients.safetensors'))]):
            r.require((path/name).is_file(),'Actual required closed child output: '+name)
    outputs={str(p):r.sha(p) for p in r.PAIR.rglob('*') if p.is_file() and not p.is_relative_to(r.PAIR/'sources')}
    sources={**prep['source_sha256'],str(r.PREP):r.sha(r.PREP),**mf['source_sha256'],str(manifest):r.sha(manifest),
             **{p:d for p,d in outputs.items() if Path(p).suffix=='.json'}}
    for path,digest in sources.items():r.require(r.sha(path)==digest, 'Actual binder source/metadata closure')
    r.require(host_work.is_file(), 'Actual root shared-host-work assessment required')
    sources[str(host_work)]=r.sha(host_work)
    bound={**prep,'bound_utc':datetime.now(timezone.utc).isoformat(),'operation':operation,'actual_outputs':outputs,'source_sha256':sources,
           'concurrent_host_work':{'path':str(host_work),'sha256':r.sha(host_work)}}
    r.write(r.BOUND,bound)
    template=r.read(r.HERE/(r.STEM+'manifest-preparation-'+r.VERSION+'.json'))
    template['source_sha256']={**sources,str(r.BOUND):r.sha(r.BOUND)}
    template['hold_reason']='Actual outputs bound; root CPU source/resource admission remains required.'
    target=r.HERE/(r.STEM+'manifest-bound-preparation-'+r.VERSION+'.json');r.write(target,template)
    print(str(r.BOUND));print(str(target))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bind',action='store_true');parser.add_argument('--job',type=Path);parser.add_argument('--manifest',type=Path);parser.add_argument('--admitted-plan',type=Path);parser.add_argument('--host-work',type=Path);args=parser.parse_args()
    if not args.bind:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"queue_dispatch":false}');return
    reader.require(args.job and args.manifest and args.admitted_plan and args.host_work, 'Explicit actual closed GPU bindings and host-work assessment required')
    bind(args.job.resolve(),args.manifest.resolve(),args.admitted_plan.resolve(),args.host_work.resolve())


if __name__=='__main__':main()

"""Measure the independently qualified native PP6 B1 policy for600seconds."""
import argparse
import copy
import json
from pathlib import Path
import shutil

import inference_adk_31b_functional as original
import inference_adk_campaign_10m as native
from inference_adk_request_screen import sha


def contract(spec):
    original.contract(spec)
    path=Path(spec['native_full_quality'])
    if sha(path)!=spec['native_full_quality_sha256']:raise ValueError('Native quality audit changed')
    audit=json.loads(path.read_text())
    if not (audit['completed'] and audit['full_corpus_complete'] and audit['full_quality_qualified'] and
            audit['unique_full_examples']==1501 and audit['zero_preemptions'] and
            audit['one_global_inflight_request_verified'] and audit['actual_canonical_six_UUID_mapping_verified']):
        raise ValueError('Require the complete independent original native B1 quality audit')
    for name,digest in audit['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Qualified quality evidence changed: '+name)
    path=Path(spec['native_full_spec']);baseline=json.loads(path.read_text())
    if audit['source_sha256'].get(str(path))!=sha(path):raise ValueError('Quality configuration is not audit-bound')
    actual=copy.deepcopy(spec['overrides']);expected=copy.deepcopy(baseline['overrides']);actual.pop('port');expected.pop('port')
    if (actual!=expected or spec['image_id']!=baseline['image_id'] or
            spec['prepared_sources_sha256']!=baseline['prepared_sources_sha256'] or
            spec['serving_gpu_uuids']!=baseline['serving_gpu_uuids']):
        raise ValueError('Preserve the complete qualified serving and agent configuration')
    if 'compile_cache' not in spec:return None
    cache=spec['compile_cache'];seed=Path(cache['directory']);manifest=seed/'manifest.json'
    if sha(manifest)!=cache['manifest_sha256']:raise ValueError('Compiler cache manifest changed')
    value=json.loads(manifest.read_text())
    if (value['image_id']!=spec['image_id'] or value['native_full_spec_sha256']!=sha(path) or
            value['native_full_quality_sha256']!=spec['native_full_quality_sha256'] or not value['files']):
        raise ValueError('Compiler cache is not from the qualified native configuration')
    for row in value['files']:
        file=seed/row['relative']
        if file.stat().st_size!=row['bytes'] or sha(file)!=row['sha256']:
            raise ValueError('Qualified compiler cache bytes changed')
    return dict(directory=seed,files=value['files'])


def configure(benchmark,uuids,cache=None):
    original_docker=benchmark.docker_command
    def docker(*args,**kwargs):
        if cache is not None:
            directory=args[2]
            for row in cache['files']:
                target=directory/row['relative'];target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(cache['directory']/row['relative'],target)
        command=original_docker(*args,**kwargs);i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5')
        command[i]='CUDA_VISIBLE_DEVICES='+','.join(uuids);return command
    benchmark.docker_command=docker


def run(args,spec):
    cache=contract(spec)
    native.run(args,spec,configure=lambda b:configure(b,spec['serving_gpu_uuids'],cache))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

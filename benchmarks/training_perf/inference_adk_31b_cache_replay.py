"""Causal prefix replay with one closed, hash-bound native compiler cache."""
import argparse
import json
from pathlib import Path,PurePosixPath
import subprocess

import inference_adk_31b_prefix_replay as replay
from inference_adk_request_screen import sha

META={'configs_hash','found_by_coordesc','time_taken_ms','triton_cache_hash'}


def cache_contract(spec):
    seed=spec['diagnostic_cache_seed'];directory=Path(seed['directory']);path=directory/'manifest.json'
    if sha(path)!=seed['manifest_sha256']:raise ValueError('Diagnostic cache manifest changed')
    manifest=json.loads(path.read_text());receipt=Path(manifest['closed_receipt'])
    if manifest['image_id']!=spec['image_id'] or manifest['pp_layer_partition']!=spec['pp_layer_partition'] or sha(receipt)!=manifest['closed_receipt_sha256']:
        raise ValueError('Cache image/placement/closed provenance changed')
    closed=json.loads(receipt.read_text())
    if closed['timed_out'] or closed['reason']!='completed':raise ValueError('Cache source is not a closed native run')
    seen=set()
    for row in manifest['files']:
        relative=PurePosixPath(row['relative']);file=directory/relative
        if relative.is_absolute() or '..' in relative.parts or len(relative.parts)<3 or relative.parts[:2] not in (('cache','vllm'),('cache','triton'),('cache','cuda')) or str(relative) in seen:
            raise ValueError('Invalid/duplicate cache path')
        seen.add(str(relative))
        if file.is_symlink() or file.stat().st_size!=row['bytes'] or sha(file)!=row['sha256']:raise ValueError('Frozen native cache bytes changed')
    if not seen:raise ValueError('Empty diagnostic cache')
    return dict(directory=directory,files=manifest['files']),manifest


def choices_from_records(records):
    return {name:{k:v for k,v in record.items() if k not in META} for name,record in records.items()}


def snapshot_choices(directory,spec):
    code='import pathlib,json; root=pathlib.Path("/cache"); print(json.dumps({str(p.relative_to(root)):json.loads(p.read_text()) for p in root.rglob("*.best_config")}))'
    result=subprocess.run(['docker','run','--rm','--read-only','--network','none','--cpus','1','--memory','128m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '--mount','type=bind,source='+str(directory/'cache/vllm')+',target=/cache,readonly','--entrypoint','/opt/adk/bin/python',spec['image'],'-c',code],capture_output=True,text=True,timeout=30)
    if result.returncode:raise RuntimeError('Cannot observe the owned run cache: '+result.stderr)
    return json.loads(result.stdout)


def screen(selected,config,directory,worker,*,clock,spec,cache,manifest):
    folder=directory/'cache_replay';folder.mkdir()
    expected={str(PurePosixPath(row['relative']).relative_to('cache/vllm')):json.loads((cache['directory']/row['relative']).read_text())
        for row in cache['files'] if row['relative'].startswith('cache/vllm/') and row['relative'].endswith('.best_config')}
    before=snapshot_choices(directory,spec);binding=dict(source_case=manifest['source_case'],seed=spec['diagnostic_cache_seed'],expected=expected,before=before,
        choices_match_before=bool(expected) and choices_from_records(before)==choices_from_records(expected))
    (folder/'cache_binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    if not binding['choices_match_before']:raise ValueError('Native startup retuned or failed to reuse the prospective cache choices')
    result=replay.screen(selected,config,directory,worker,clock=clock,spec=spec);after=snapshot_choices(directory,spec)
    binding.update(after=after,choices_match_after=choices_from_records(after)==choices_from_records(expected));(folder/'cache_binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    result.update(diagnostic_cache_source=manifest['source_case'],cache_choices_match_before_and_after=binding['choices_match_before'] and binding['choices_match_after'])
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    replay.diagnostic.contract(spec);cache,manifest=cache_contract(spec)
    def setup(benchmark):
        replay.diagnostic.canary.target.configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec,cache=cache,manifest=manifest)
    replay.diagnostic.canary.target.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

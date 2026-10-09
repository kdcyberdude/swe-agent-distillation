"""Materialize prospective strict CPU routes after exact GPU metadata is sealed."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN-tiled-FP32-head-resume-20261008'
EXPECTED={'GPU_admitted_plan':('admitted-plan-v1.json','99a9fff0b731fa9d443202f264c0d2f9ed249ab074d463e49439185b8824cfcd'),
 'GPU_manifest':('manifest-v1.json','75310cd0123e761d3fc6b29f5823b8880f82ec70441cef9106bfa7a585eadd70'),
 'GPU_source_admission':('root-source-admission-v1.json','b4fd34110ffe69729ad6c988105e86ef0a96c67e411f7293173fa73a59fd002b')}


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run():
    routepath=HERE/(PREFIX+'-CPU-route-preparation-v1.json')
    if sha(routepath)!='8dabf66d329575ac892c122a5d9af93852ab3c5a503de32a3f7e3e130b7c8ddc':
        raise ValueError('Held route changed')
    route=json.loads(routepath.read_text());links={}
    for name,(suffix,digest) in EXPECTED.items():
        path=HERE/(PREFIX+'-'+suffix)
        if sha(path)!=digest:raise ValueError('Root sealed metadata changed: '+name)
        links[name]=dict(path=str(path),sha256=digest)
    held=json.loads(Path(route['GPU_preparation']['path']).read_text())
    actual=json.loads(Path(links['GPU_admitted_plan']['path']).read_text())
    manifest=json.loads(Path(links['GPU_manifest']['path']).read_text())
    if not (set(actual)-set(held)=={'root_source_admission'}
        and actual['root_source_admission']==links['GPU_source_admission']
        and actual['default_off'] is False and actual['dispatch_admitted'] is True):
        raise ValueError('Actual root GPU admission differs')
    for key,value in held.items():
        if key not in ('default_off','dispatch_admitted','source_sha256') and actual[key]!=value:
            raise ValueError('Protected held GPU field changed: '+key)
    if not all(actual['source_sha256'].get(key)==value for key,value in held['source_sha256'].items()):
        raise ValueError('Frozen GPU source omitted')
    if manifest['source_sha256']!={**actual['source_sha256'],links['GPU_admitted_plan']['path']:links['GPU_admitted_plan']['sha256']}:
        raise ValueError('Exact actual source closure differs')
    metric=HERE/'grpo31-TRAIN-native-head-capture-resume-20261008-readout-v2.py'
    if sha(metric)!='71096fd2c45bdc42ee90ecbbc10c768a6df2e038c37225959388f46229b343a4':
        raise ValueError('Original FP64 metric source changed')
    sources={**route['frozen_source_sha256'],str(routepath):sha(routepath),str(Path(__file__).resolve()):sha(__file__),
       str(metric):sha(metric),route['reference_vectors']['path']:route['reference_vectors']['sha256'],
       **{link['path']:link['sha256'] for link in links.values()}}
    prep=dict(schema='grpo31_tiled_FP32_head_strict_CPU_preparation_v2',default_off=True,
      dispatch_admitted=False,root_authorized_once=False,**links,
      GPU_preparation=route['GPU_preparation'],GPU_job_path=route['GPU_job_path'],
      gpu_uuid=route['gpu_uuid'],capture_boot_id=route['capture_boot_id'],reference_vectors=route['reference_vectors'],
      thresholds=route['thresholds'],limits=route['limits'],command=route['command'],
      source_sha256=dict(sorted(sources.items())),actual_GPU_outcome_read=False,
      qualification_scope='Same represented retained2row and repeated128row operation only; actual32k learner/fullnativeJac/update/quality pending.',
      head_stream_passes=0,new_FP64_head_passes=0)
    output=Path(route['held_CPU_preparation_path'])
    with output.open('x') as stream:json.dump(prep,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(dict(status='PROSPECTIVE_STRICT_CPU_PREPARATION_READY',path=str(output),sha256=sha(output))))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return
    run()


if __name__=='__main__':main()

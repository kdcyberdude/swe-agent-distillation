"""Metadata-only exact actual suffix input binder; never dispatches or scores."""
import argparse
import copy
import json
from pathlib import Path

from e2b_next_TRAIN27_group_resume_20261009_v1 import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREPARATION = HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v3.json'
CPU_PREPARATION = HERE/'e2b-next-TRAIN27-readout-resume-20261009-preparation-v3.json'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path).resolve(); return {'path': str(path), 'sha256': sha(path)}


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def bind(job, admitted_plan, manifest, root_review):
    job, admitted_plan, manifest, root_review = [Path(p).resolve() for p in (job, admitted_plan, manifest, root_review)]
    prep, actual, mf = read(PREPARATION), read(admitted_plan), read(manifest)
    canonical=read(ROOT/'benchmarks/task_ids.json')
    require(prep['selected_task']==actual['selected_task']=={'task_number':27,'instance_id':'fastapi_14306'}
        and canonical[26]=='fastapi_14306','Outer canonical task27 binding changed')
    require(read(job/'job.json') == mf and mf['label'] == job.name
        and sha(job/'job.json') == read(job/'launch.json')['job_sha256']
        and read(job/'receipt.json')['label'] == job.name and read(job/'receipt.json')['reason'] == 'completed'
        and read(job/'receipt.json')['exit_code'] in (0,1) and not read(job/'receipt.json')['timed_out'],
        'Only an exact actually closed original six-collector queue operation may be bound')
    review = ref(root_review)
    require(actual['root_source_admission'] == review, 'Exact root source admission differs')
    extras = {key:value for key,value in actual.items() if key not in prep}
    root_sources = {path:digest for path,digest in actual['source_sha256'].items()
        if path not in prep['source_sha256'] and path != str(PREPARATION)}
    require(root_sources.get(review['path']) == review['sha256'], 'Root review not in actual source closure')
    operation = {'preparation':ref(PREPARATION), 'admitted_plan':ref(admitted_plan), 'manifest':ref(manifest),
        'job':str(job), 'root_metadata':extras, 'root_source_admission':review, 'root_sources':root_sources}
    draft = copy.deepcopy(read(CPU_PREPARATION))
    draft.update(operation=operation, expected_job_label=job.name,
        source_sha256={**draft['source_sha256'],str(Path(__file__).resolve()):sha(__file__),
            **{ref(path)['path']:ref(path)['sha256'] for path in (CPU_PREPARATION,admitted_plan,manifest,root_review,
                job/'job.json',job/'launch.json',job/'receipt.json')}})
    # All guarded actual operation checks run without importing any episode/math/framework.
    import e2b_next_TRAIN27_readout_resume_20261009_v1 as reader
    scope = reader.prepared().assess.__globals__
    # Source/archive hashing belongs to the admitted strict CPU reader, not this small binder.
    require(draft['operation']['manifest']['sha256'] == sha(job/'job.json')
        and scope['WORKER'] == Path(prep['worker']), 'Exact actual operation/reader executable route differs')
    output = HERE/'e2b-next-TRAIN27-readout-actual-input-draft-resume-20261009-v2.json'
    write(output,draft)
    cpu_manifest = {'label':'e2b_next_TRAIN27_CPU_readout_resume_20261009_v2','kind':'cpu','gpus':[],
        'cpu_threads':1,'worker_threads':1,'max_ram_gib':2,'timeout_seconds':150,'environment':{},
        'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,'decision':draft['decision'],
        'hold_reason':'HELD exact closed original six-collector operation; root admits CPU source/cost and dispatches.',
        'command':['/usr/bin/python3',draft['reader'],'--run','--plan',
            str(HERE/'e2b-next-TRAIN27-readout-admitted-plan-resume-20261009-v1.json'),
            '--output',draft['proposed_CPU_output']],
        'source_sha256':{**draft['source_sha256'],str(output):sha(output)}}
    write(HERE/'e2b-next-TRAIN27-readout-manifest-preparation-resume-20261009-v2.json',cpu_manifest)
    return {'status':'HELD_ACTUAL_INPUT_BOUND','draft':ref(output),'GPU_receipt_exit_code':read(job/'receipt.json')['exit_code']}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--bind',action='store_true')
    parser.add_argument('--job',type=Path); parser.add_argument('--admitted-plan',type=Path)
    parser.add_argument('--manifest',type=Path); parser.add_argument('--root-review',type=Path)
    args=parser.parse_args()
    if not args.bind:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_Docker_framework_calls":0}');return
    require(all((args.job,args.admitted_plan,args.manifest,args.root_review)), 'Exact actual metadata inputs required')
    print(json.dumps(bind(args.job,args.admitted_plan,args.manifest,args.root_review)))


if __name__ == '__main__':
    main()

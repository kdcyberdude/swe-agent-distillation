"""One stdlib full-data validation before the exclusive six-GPU comparison."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-native-packed-backward-resume-20261008-host-layout-'
spec=importlib.util.spec_from_file_location('host_layout_original_data_validation',HERE/(PREFIX+'cache-v1.py'))
cache=importlib.util.module_from_spec(spec);spec.loader.exec_module(cache)
PREP=HERE/(PREFIX+'shared-validation-preparation-v3.json')
ADMITTED=HERE/(PREFIX+'shared-validation-admitted-plan-v3.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_shared_validation_resume_20261008_v3'


def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def producer_gate(plan):
    pins=plan['producer'];actual=cache.read(pins['result']['path'])
    cache.require(all(cache.sha(pin['path'])==pin['sha256'] for pin in pins.values()),'Exact actual full producer identity')
    ap=cache.read(pins['admitted_plan']['path']);mf=cache.read(pins['manifest']['path']);receipt=cache.read(pins['receipt']['path'])
    cache.require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
        and receipt['gpus']==mf['gpus']==[] and receipt['label']==mf['label'] and receipt['wall_seconds']<=600,'Actual bounded full240 CPU producer')
    cache.require(actual['status']=='FULL240_NATIVE_CPU_LAYOUT_BYTES_AND_DERIVATION_BUILT' and actual['native_group_witnesses']==240
        and actual['derived_payload_bytes']==16535715840 and actual['all_native_layout_bytes_shapes_strides_exact'] is True
        and actual['data_validation']['all_artifact_hashes_checked'] is True and actual['plan_sha256']==pins['admitted_plan']['sha256']
        and actual['source_sha256']==ap['source_sha256'] and actual['data_manifest']==pins['data_manifest']
        and ap['derived_data_policy']==plan['derived_data_policy'],'Original complete native bytes/data-policy producer gate')
    manifest=cache.read(pins['data_manifest']['path'])
    cache.require(manifest['scope']=='FULL240' and len(manifest['layers'])==60 and [r['layer'] for r in manifest['layers']]==list(range(60))
        and manifest['derivation_plan_sha256']==pins['admitted_plan']['sha256'],'Complete actual producing manifest')
    return manifest


def validation_closure(pin):
    cache.require(set(pin)=={'path','sha256'} and pin['path']==str(JOB/'worker/result.json') and cache.sha(pin['path'])==pin['sha256'],'Exact shared parent validation result')
    value=cache.read(pin['path']);ap=cache.read(ADMITTED);mf=cache.read(JOB/'job.json');receipt=cache.read(JOB/'receipt.json')
    cache.require(value['status']=='FULL240_SHARED_PARENT_DATA_VALIDATION_PASS' and value['validation']['all_artifact_hashes_checked'] is True
        and value['plan_sha256']==cache.sha(ADMITTED) and value['source_sha256']==ap['source_sha256']
        and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
        and receipt['gpus']==mf['gpus']==[] and receipt['label']==mf['label']==JOB.name,'Earned closed original shared parent validation')
    producer_gate(ap)
    manifest=cache.read(ap['producer']['data_manifest']['path'])
    cache.require(value['validation']['layers']==manifest['layers'] and value['validation']['manifest_sha256']==ap['producer']['data_manifest']['sha256'],'Validation binds actual immutable complete manifest')
    cache.require(all(cache.stat(r['artifact']['path'])==r['artifact']['stat'] and Path(r['artifact']['path']).stat().st_mode&0o222==0 for r in manifest['layers']),'Current readonly derived stats after parent hash')
    return {**ap['source_sha256'],**{str(path):cache.sha(path) for path in (ADMITTED,JOB/'job.json',JOB/'launch.json',JOB/'receipt.json',Path(pin['path']))}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}');return
    cache.require(args.plan and args.plan.resolve()==ADMITTED and args.output and args.output.resolve()==JOB/'worker','Exact root CPU validation operation')
    prep,plan=cache.read(PREP),cache.read(args.plan)
    cache.require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off'] and plan['dispatch_allowed']
        and set(plan)-set(prep)=={'root_source_admission'},'Root source/data-policy CPU admission only')
    cache.require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected validation fields')
    review=plan['root_source_admission'];cache.require(set(review)=={'path','sha256'} and cache.sha(review['path'])==review['sha256'],'Root data-policy/source review')
    closure={**prep['source_sha256'],str(PREP):cache.sha(PREP),review['path']:review['sha256']}
    cache.require(plan['source_sha256']==closure,'Exact admitted CPU source closure')
    for name,digest in closure.items():cache.require(cache.sha(name)==digest,'Current exact validation source')
    launch,mf=cache.read(JOB/'launch.json'),cache.read(JOB/'job.json')
    expected={**plan['queue_template'],'default_off':False,'source_sha256':{**closure,str(ADMITTED):cache.sha(ADMITTED)}}
    cache.require(mf==expected and mf['gpus']==launch['gpus']==[] and launch['source_sha256']==mf['source_sha256']
        and launch['job_sha256']==cache.sha(JOB/'job.json') and launch['command']==[x.replace('{output}',str(args.output)) for x in mf['command']],'Exact CPU queue launch')
    for name,digest in mf['source_sha256'].items():cache.require(cache.sha(JOB/'sources'/digest)==digest,'Exact archived validation source')
    cache.require(sorted(os.sched_getaffinity(0))==launch['cores'] and len(launch['cores'])==1 and os.environ['CUDA_VISIBLE_DEVICES']==''
        and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One CPU/math1/empty CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.alarm(110);began=time.monotonic()
    args.output.mkdir(exist_ok=False);result={'status':'FAILED','plan_sha256':cache.sha(ADMITTED),'source_sha256':closure,'schema':'FULL240_shared_parent_validation_v3'}
    try:
        producer_gate(plan);pin=plan['producer']['data_manifest']
        result.update(validation=cache.validate_data(pin['path'],pin['sha256']),status='FULL240_SHARED_PARENT_DATA_VALIDATION_PASS',producer=plan['producer'],full_derived_hash_scans=1)
    except BaseException as error:result['failure']=type(error).__name__+': '+str(error)
    peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    result['resources']={'CPU_affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'AS_bytes':2*2**30,'actual_VmHWM_bytes':peak,'RSS_cap_bytes':2*2**30,'seconds':time.monotonic()-began,'GPU_framework_calls':0}
    cache.require(peak<=2*2**30,'Physical CPU validation RAM cap');write(args.output/'result.json',result);signal.alarm(0)
    print(json.dumps({'status':result['status'],'result_sha256':cache.sha(args.output/'result.json'),'resources':result['resources']}))
    if result['status']=='FAILED':raise SystemExit(1)


if __name__=='__main__':main()

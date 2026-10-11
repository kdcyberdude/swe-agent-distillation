"""Default-off root assembly using the original pure current-authority guards."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-original-K6-native-M2-prep-resume-20261011-'
PREP_PATH=HERE/(PREFIX+'preparation-v1.json')
ORIGINAL=HERE/'e2b-grpo-private-expand-root-assembly-resume-20261011-assemble-v1.py'
ORIGINAL_SHA='1ffdd61d9ddb188682ce235b3f508d4e50dec7fcf1a5425ac31e7486514a1685'
OUTPUTS={key:str(HERE/('e2b-grpo-original-K6-native-M2-root-resume-20261011-'+suffix)) for key,suffix in
    [('packet','packet-v1.json'),('authority','authority-v1.json'),('plan','plan-v1.json'),('manifest','manifest-v1.json'),('result','result-v1.json')]}


def require(ok,message):
    if not ok:raise ValueError(message)


def original_namespace():
    raw=ORIGINAL.read_bytes();require(hashlib.sha256(raw).hexdigest()==ORIGINAL_SHA,'Exact original pure root authority helper')
    namespace=dict(__name__='_e2b_M2_original_root_assembly',__file__=str(ORIGINAL))
    exec(compile(raw,str(ORIGINAL),'exec'),namespace);return namespace


def construct(prep,review,identity,original,dispatch,interpreter_identity,context,input_refs,prep_ref,review_ref):
    ns=original_namespace();source=ORIGINAL.read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='construct')
    before=ast.get_source_segment(source,node);changed=before
    seams=[("len(prep['source_sha256']) == 126","len(prep['source_sha256']) == SOURCE_COUNT"),
        ("len(plan['source_sha256']) == 127","len(plan['source_sha256']) == SOURCE_COUNT+1"),
        ('Exact published independent 126-source review','Exact published independent native M2 source review'),
        ('Exact 127-source actor plan; no helper keys appended','Exact native M2 source map plus PREP self; no helper keys appended'),
        ('Original native/private registered expand graph1 actor screen; complete constructor/profile/capture eligibility held; no GRPO cycle or quality promotion',
         'Two unchanged original K6 first ACTING bodies/seeds in native eager M2; actual row1 q/RNG/commits/fit/cleanup required; no graph1 gain, full-cycle or quality promotion')]
    for a,b in seams:
        require(changed.count(a)==1,'One current root construction seam');changed=changed.replace(a,b,1)
    inverse=changed
    for a,b in reversed(seams):inverse=inverse.replace(b,a,1)
    require(inverse==before,'Whole original constructor inverse; all owner/model/interpreter/port/lease guards retained')
    ns.update(PREP=prep_ref,REVIEW=review_ref,OUTPUTS=OUTPUTS,ACTOR=PREFIX,SOURCE_COUNT=len(prep['source_sha256']))
    exec(compile(changed,str(ORIGINAL)+':native-M2-source-identity-only','exec'),ns)
    products=ns['construct'](prep,review,identity,original,dispatch,interpreter_identity,context,input_refs)
    require(products['plan']['schema']=='e2b_original_K6_native_M2_plan_v1'
        and products['plan']['arms']==['native_M2'] and products['plan']['budget']==prep['root_plan_skeleton']['budget']
        and products['plan']['graph_configuration'] is None and products['plan']['native_M2_operands']==prep['operands'],
        'Exact independent native eager cohort, original two requests and bounded lifecycle')
    return products


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--assemble',action='store_true')
    for key in ('decision','cost','dispatch'):parser.add_argument('--'+key);parser.add_argument('--'+key+'-sha')
    args=parser.parse_args()
    if not args.assemble:
        require(all(getattr(args,k) is None for k in vars(args) if k!='assemble'),'Default off accepts no root inputs')
        print(json.dumps(dict(default_off=True,outputs_created=0,GPU_calls=0)));return
    ns=original_namespace();reads=ns['Reads']()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU-only root assembly/math1')
    require(all(not Path(p).exists() and not Path(p).is_symlink() for p in OUTPUTS.values()),'All fresh create-only products')
    refs={}
    for key in ('decision','cost','dispatch'):
        name,digest=getattr(args,key),getattr(args,key+'_sha')
        require(name and digest and Path(name).is_absolute(),'Absolute pinned root input '+key)
        refs[key]=dict(path=name,bytes=Path(name).stat().st_size,sha256=digest)
    decision,cost,dispatch=[reads.metadata(refs[key]) for key in ('decision','cost','dispatch')]
    own=reads.raw(str(Path(__file__).resolve()));script=dict(path=str(Path(__file__).resolve()),bytes=len(own),sha256=hashlib.sha256(own).hexdigest())
    refs['assembly_script']=script
    prep_ref=dict(path=str(PREP_PATH),bytes=PREP_PATH.stat().st_size,sha256=hashlib.sha256(reads.raw(str(PREP_PATH))).hexdigest())
    require(decision['schema']=='e2b_original_K6_native_M2_root_assembly_decision_v1' and decision['root_authorized_once'] is True
        and decision['assembly_script']==script and decision['source_preparation']==prep_ref
        and decision['outputs']==OUTPUTS and decision['cost']==refs['cost'] and decision['fresh_dispatch']==refs['dispatch'],
        'Exact separately inspected root decision')
    require(cost['schema']=='e2b_private_expand_actual_root_assembly_cost_v1' and cost['budget']==ns['FUTURE_COST'],'Unchanged bounded CPU-only authority cost')
    prep=reads.metadata(prep_ref);review_ref=decision['independent_actor_review'];review=reads.metadata(review_ref)
    assembly_ref=decision['independent_assembly_review'];assembly=reads.metadata(assembly_ref)
    require(assembly['source_review_passed'] is True and assembly['blockers']==[]
        and assembly['reviewed_source_sha256'].get(script['path'])==script['sha256']
        and all(assembly['reviewed_source_sha256'].get(k)==v for k,v in prep['source_sha256'].items()),'Complete published independent assembly source map')
    refs['independent_assembly_review']=assembly_ref
    identity=reads.metadata(ns['IDENTITY']);original=reads.metadata(prep['retained_original_packet'])
    interpreter=reads.metadata(dispatch['interpreter']['identity_receipt'])
    source={name:hashlib.sha256(reads.raw(name)).hexdigest() for name in prep['source_sha256']}
    context=dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),monotonic_ns=time.monotonic_ns(),
        model_stat=ns['same_stat'](identity['model']['path']),adapter_stat=ns['same_stat'](identity['adapter']['path']),
        interpreter_realpath=str(Path(ns['INTERPRETER']).resolve()),interpreter_stat=ns['same_stat'](ns['INTERPRETER']),source_sha256=source)
    products=construct(prep,review,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref)
    products['result']=dict(schema='e2b_original_K6_native_M2_root_assembly_result_v1',passed=True,outputs={k:ns['ref'](OUTPUTS[k],v) for k,v in products.items()},
        input_refs=refs,source_count=len(source)+1,logical_source_metadata_bytes=reads.bytes,actual_payload_hash_passes=0,
        GPU_calls=0,framework_imports=0,queue_actions=0,leases_acquired=0,services_started=0,runtime_fit_q_RNG_M2_quality_whole_cycle_held=True)
    for key,value in products.items():require(len(ns['encoded'](value))<=2**21,'Bounded root product')
    for key,value in products.items():
        with Path(OUTPUTS[key]).open('xb') as stream:stream.write(ns['encoded'](value));stream.flush();os.fsync(stream.fileno())
        Path(OUTPUTS[key]).chmod(0o444)
    print(json.dumps(products['result']))


if __name__=='__main__':main()

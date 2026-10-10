"""Focused source/causal controls only; never opens a captured actor trace."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

H=Path(__file__).resolve().parent
PREFIX='e2b-grpo-native-graph-profile-correlation-fix-resume-20261011-'
OLD='e2b-grpo-native-graph-profile-readout-next-resume-20261011-'
READER=H/(PREFIX+'reader-v2.py')

def require(ok,message):
    if not ok:raise ValueError(message)

def pin(path,raw=None):
    raw=path.read_bytes() if raw is None else raw
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    raw=path.read_bytes();ns=dict(__name__=name,__file__=str(path))
    exec(compile(raw,str(path),'exec'),ns);return ns,raw

def main():
    started=time.perf_counter();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45/empty CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    logical=0
    def audit(event,args):
        nonlocal logical
        if event=='import':require(str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy'),'No framework')
        require(event not in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'),'No launch/network')
        if event!='open' or isinstance(args[0],int):return
        path=Path(os.fsdecode(args[0]));mode=args[1];flags=args[2] if type(args[2]) is int else 0
        write=isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)
        if write:
            require(str(path).startswith('/tmp/e2b-correlation-fix-proof-') or path in
                    (H/(PREFIX+'source-proof-v2.json'),H/(PREFIX+'source-review-v2.json')),'Only own receipt/private temporary writes')
            return
        require('/models/' not in str(path) and '/gpu_queue/jobs/' not in str(path) and
                not str(path).endswith(('.safetensors','.so')),'No actual actor/model/library/artifact reads')
        if path.is_file():
            size=path.stat().st_size;require(size<=2*2**20 and logical+size<=32*2**20,'Source fixture budget');logical+=size
    sys.addaudithook(audit)
    old,old_raw=load(H/(OLD+'reader-v1.py'),'_old_decoder_control')
    fixture,_=load(H/(OLD+'source-proof-v1.py'),'_fixture_source_only')
    reader,raw=load(READER,'_correlation_fix_source_proof')
    source=reader['_rendered_source'];require(reader['_compose_source'](old_raw)==source,'Actual whole-source inverse')
    def bodies(text):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    before,after=bodies(old_raw.decode()),bodies(source)
    require(all(before[k]==after[k] for k in before if k not in ('decode','run','main')),'All original read/native-validator/source bodies unchanged')
    require(reader['LIMITS']==old['LIMITS'] and reader['META']==old['META'] and reader['PROFILE_SHA']==old['PROFILE_SHA']
            and reader['PROFILE_PREP']==old['PROFILE_PREP'] and reader['JOB']==old['JOB'],'Exact original caps/job/provider/16 metadata inputs')
    trace=fixture['trace_fixture']();base=reader['decode'](trace);oldbase=old['decode'](trace)
    unchanged=('event_count','captured_device_events','captured_device_envelope_ns','captured_device_sum_ns','captured_device_union_ns',
               'captured_device_envelope_idle_ns','stream_union_ns','concurrency','top_GPU_kernels','top_CPU_events','CPU_scope',
               'whole_request_or_complete_cycle_ROI','GPU_head_sampler_observer_attribution','profile_overhead','qualification')
    def checked(value):
        new=reader['decode'](value);prior=old['decode'](value)
        require(all(new[k]==prior[k] for k in unchanged),'Every original GPU/CPU interval total and held scope preserved')
        return new
    require(all(base[k]==oldbase[k] for k in unchanged) and base['model_correlated_GPU_events']==3
            and base['model_correlated_GPU_sum_ns']==25000 and base['correlation_conflicts']==0,'Unambiguous original fixture unchanged')
    controls=[]
    def case(name,value,models,conflicts,launches=None):
        out=checked(value);require(out['model_correlated_GPU_events']==models and out['correlation_conflicts']==conflicts,name)
        if launches is not None:require(out['GPU_exact_launch_linked_events']==launches,name+' launch closure')
        controls.append(dict(name=name,model_events=models,conflicts=conflicts));return out
    cross=copy.deepcopy(trace);extra=copy.deepcopy(cross['traceEvents'][2]);extra['tid']=2;cross['traceEvents'].append(extra)
    require(old['decode'](cross)['model_correlated_GPU_events']==3 and old['decode'](cross)['correlation_conflicts']==0,'Retained V1 conflicting-lane error reproduced')
    case('distinct_host_lanes_unknown',cross,2,1,2)
    for key in ('pid','tid'):
        invalid=copy.deepcopy(trace);invalid['traceEvents'][2].pop(key)
        case('missing_'+key+'_unknown',invalid,2,1,2)
    overlap=copy.deepcopy(trace);extra=copy.deepcopy(overlap['traceEvents'][0]);extra.update(ts=0,dur=20);overlap['traceEvents'].append(extra)
    case('overlapping_same_name_occurrences_unknown',overlap,1,2,3)
    duplicate=copy.deepcopy(trace);duplicate['traceEvents'].append(copy.deepcopy(duplicate['traceEvents'][0]))
    case('duplicate_same_lane_interval_occurrences_unknown',duplicate,1,2,3)
    compatible=copy.deepcopy(trace);extra=copy.deepcopy(compatible['traceEvents'][2]);extra.update(cat='cuda_driver',name='cuGraphLaunch');compatible['traceEvents'].append(extra)
    case('same_lane_runtime_driver_same_interval_unique_owner',compatible,3,0,3)
    nested=copy.deepcopy(trace);extra=copy.deepcopy(nested['traceEvents'][2]);extra.update(cat='cuda_driver',name='cuGraphLaunch',ts=1.25,dur=.5);nested['traceEvents'].append(extra)
    case('same_lane_runtime_driver_nested_unique_owner',nested,3,0,3)
    reused=copy.deepcopy(trace);extra=copy.deepcopy(reused['traceEvents'][2]);extra.update(ts=0,dur=.5);reused['traceEvents'].append(extra)
    case('disjoint_same_lane_repeated_correlation_unknown',reused,2,1,2)
    repeated=copy.deepcopy(trace);repeated['traceEvents'].append(copy.deepcopy(repeated['traceEvents'][2]))
    case('duplicate_runtime_link_unknown',repeated,2,1,2)
    two_owners=copy.deepcopy(compatible);two_owners['traceEvents'][-1].update(ts=.5,dur=2)
    extra=copy.deepcopy(two_owners['traceEvents'][0]);extra.update(ts=0,dur=3);two_owners['traceEvents'].append(extra)
    case('compatible_API_records_without_one_unique_owner_unknown',two_owners,2,1,3)
    missing=copy.deepcopy(trace)
    for e in missing['traceEvents']:e['args'].pop('correlation',None)
    case('missing_correlation_unknown',missing,0,0,0)
    no_model=copy.deepcopy(trace);no_model['traceEvents']=[e for e in no_model['traceEvents'] if e['cat']!='user_annotation']
    case('absent_model_annotations_unknown',no_model,0,0,3)
    wrong=copy.deepcopy(trace);wrong['traceEvents'][5]['args']['device']=1
    try:reader['decode'](wrong)
    except ValueError:controls.append(dict(name='wrong_device_rejected'))
    else:raise AssertionError('wrong device')
    with tempfile.TemporaryDirectory(prefix='e2b-correlation-fix-proof-',dir='/tmp') as tmp:
        path=Path(tmp)/'synthetic.pt.trace.json';data=json.dumps(cross,separators=(',',':')).encode();require(len(data)<=65536,'Tiny trace cap');path.write_bytes(data)
        reference=pin(path,data);reference['stat']=reader['identity'](path.stat());reads=reader['Reads']()
        actual=reader['decode'](reader['parse'](reads.read(reference,'raw'),trace=True))
        require(actual==reader['decode'](cross) and reads.raw_opens==1 and reads.bytes['raw']==len(data)
                and reads.records[str(path)]['sha256']==reference['sha256'],'Actual one-FD hash/stat/parser path')
        try:reads.read(reference,'raw')
        except ValueError:controls.append(dict(name='raw_second_pass_rejected'))
        else:raise AssertionError('second raw pass')
    saved=sys.argv;sys.argv=[str(READER)]
    try:exec(compile(raw,str(READER),'exec'),dict(__name__='__main__',__file__=str(READER)))
    finally:sys.argv=saved
    prep_path=H/(OLD+'preparation-v1.json');prep_raw=prep_path.read_bytes();prep=json.loads(prep_raw)
    source_map=dict(prep['source_sha256'])
    own=(READER,Path(__file__),H/(PREFIX+'guide-v2.md'),H/(PREFIX+'cost-v2.json'))
    for p in own:source_map[str(p)]=pin(p)['sha256']
    source_map[str(prep_path)]=hashlib.sha256(prep_raw).hexdigest()
    require(len(prep['source_sha256'])==140 and source_map[str(H/(OLD+'reader-v1.py'))]==reader['_V1_SHA'],'Published original provider closure')
    for path,sha in source_map.items():require(type(path) is str and type(sha) is str and len(sha)==64,'Exact published pin schema')
    require(not any(k in sys.modules for k in ('torch','vllm','triton','numpy')),'No framework loaded')
    result=dict(schema='e2b_native_graph_correlation_fix_source_proof_v2',source_preparation_passed=True,gates=9,
        focused_controls=controls,reader=pin(READER,raw),predecessor=pin(H/(OLD+'reader-v1.py'),old_raw),
        source_sha256=source_map,whole_source_inverse=True,unchanged_native_metadata_validators='Reused frozen V1 bodies; no actual or broad historical replay',
        retained_V1_blocker=dict(conflicting_lane_old_model_events=3,correct_model_events=2,old_conflicts=0,correct_conflicts=1),
        baseline_synthetic_trace=base,actual_raw_job_archive_model_tensor_header_DSO_framework_GPU_service_lease_reads=0,
        future_actual_read_authorized=False,
        CPU45_cost=dict(source_fixture_read_bytes=logical,wall_seconds=time.perf_counter()-started,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,RAM_limit_bytes=2**30))
    out=H/(PREFIX+'source-proof-v2.json')
    with out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    review=dict(schema='author_e2b_native_graph_correlation_fix_source_review_v2',source_preparation_passed=True,source_review_passed=True,
        independent=False,independent_root_review_required=True,gates=9,blockers=[],reviewed_source_sha256=source_map,
        proof=pin(out),reader=result['reader'],predecessor=result['predecessor'],actual_read_authorized=False,
        limits=reader['LIMITS'],future_permit_schema='e2b_native_graph_profile_reader_root_permit_v1',
        future_output=str(H/(PREFIX+'actual-report-v2.json')),future_failure=str(H/(PREFIX+'actual-failure-v2.json')),
        future_absolute_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1',
                                 'timeout','120s','/usr/bin/python3','-B',str(READER),'--run','--permit','<ABSOLUTE_FROZEN_ROOT_PERMIT>','--permit-sha','<EXACT_SHA256>'],
        root_dependencies=['Independent exact V2 review/full published provider map','Separate unchanged-limit root cost','Successful exact native job/metadata/cleanup closure',
                           'Canonical exact trace inventory and create-only V2 output/failure','One actual raw FD/hash pass; no new GPU capture'])
    out=H/(PREFIX+'source-review-v2.json')
    with out.open('x') as f:json.dump(review,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(json.dumps(dict(source_preparation_passed=True,gates=9,focused_controls=len(controls),wall_seconds=result['CPU45_cost']['wall_seconds'],source_bytes=logical)))

if __name__=='__main__':main()

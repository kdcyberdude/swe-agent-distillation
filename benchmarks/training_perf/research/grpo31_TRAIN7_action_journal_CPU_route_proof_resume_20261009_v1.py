"""Source-only exact admission route positives/negatives; future bindings stay inert."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from types import FunctionType
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v2 as reader

H=Path(__file__).resolve().parent

def main():
    reader.require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Source-only CPU45')
    began=time.monotonic();results=[]
    for mode in ('audit','chunk','join'):
        prep=H/(reader.PREFIX+'-readout-'+mode+'-preparation-v2.json');held=json.loads(prep.read_text())
        links={key:{'path':'/INERT-SOURCE-FIXTURE/'+key,'sha256':'1'*64} for key in ('root_source_admission','GPU_manifest','GPU_admitted_plan')}
        spec=dict(held,default_off=False,dispatch_admitted=True,**links)
        if mode in ('chunk','join'):spec.update(observer_audit={'path':'/INERT-SOURCE-FIXTURE/observer_audit','sha256':'2'*64},attempt_index=2)
        if mode=='chunk':spec.update(call_start=0,call_count=8)
        if mode=='join':spec['CURRENT_chunks']=[{'path':'/INERT-SOURCE-FIXTURE/actual_chunk','sha256':'3'*64}]
        all_links=[x for k,x in spec.items() if k in ('root_source_admission','GPU_manifest','GPU_admitted_plan','observer_audit')]
        if mode=='join':all_links+=spec['CURRENT_chunks']
        wanted={**held['source_sha256'],str(prep):reader.sha(prep),**{x['path']:x['sha256'] for x in all_links}}
        spec['source_sha256']=wanted
        def inert_pinned(item):
            reader.require(item in all_links,'Only explicitly inert fixture binding');return {'source_fixture_only':True}
        def inert_sha(path):
            reader.require(str(path) in wanted,'Only declared fixture/current frozen metadata source');return wanted[str(path)]
        namespace=dict(reader.admission.__globals__,pinned=inert_pinned,sha=inert_sha)
        f=reader.admission
        admit=FunctionType(f.__code__,namespace,f.__name__,f.__defaults__,f.__closure__)
        actual=reader.actual_path(spec,mode,2);admit(spec,actual,mode,2)
        failures=[]
        cases=[('wrong_actual_route',spec,actual.with_name('WRONG.json')),
            ('default_off',dict(spec,default_off=True),actual),
            ('density_threshold_change',dict(spec,original_density_limits={'mean_abs':.03,'max_abs':.10}),actual),
            ('missing_source',dict(spec,source_sha256={}),actual)]
        for name,bad,path in cases:
            try:admit(bad,path,mode,2)
            except ValueError as exc:failures.append({'case':name,'error':str(exc)})
            else:raise ValueError('Protected original CPU admission accepted '+name)
        results.append({'mode':mode,'actual_declared_route':str(actual),'exact_admission_positive':True,'negatives':failures})
    result={'schema':'TRAIN7_journal_original_CPU_admission_source_fixture_v1','status':'ALL_ORIGINAL_CPU_ROUTE_AND_PROTECTION_GATES_PASS',
        'source_fixture_only':True,'actual_GPU_receipt_or_reward_or_native_density_admission':False,
        'actual_evidence_links_remain_pending':True,'results':results,
        'source_sha256':{str(p):reader.sha(p) for p in [Path(__file__).resolve(),Path(reader.__file__)]},
        'CPU':{'affinity':[45],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'seconds':time.monotonic()-began,
            'proc_status':{line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))},'GPU_HTTP_framework_or_numeric_payload_reads':0}}
    output=H/(reader.PREFIX+'-CPU-route-source-proof-v1.json')
    with output.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    guide=json.loads((H/(reader.PREFIX+'-root-ready-guide-v2.json')).read_text())
    guide.update(schema='TRAIN7_original_epoch2_action_journal_root_admission_guide_v3',
        previous_held_guide={'path':str(H/(reader.PREFIX+'-root-ready-guide-v2.json')),'sha256':reader.sha(H/(reader.PREFIX+'-root-ready-guide-v2.json'))},
        CPU_route_source_proof={'path':str(output),'sha256':reader.sha(output)},
        capacity_episode_registration_source_proof={'path':str(H/'grpo31-TRAIN7-journal-registration-source-fixture-result-v1.json'),
            'sha256':reader.sha(H/'grpo31-TRAIN7-journal-registration-source-fixture-result-v1.json')},
        exact_GPU_admitted_path=str(reader.worker.ADMITTED),exact_GPU_manifest_path=str(H/(reader.PREFIX+'-manifest-admitted-v2.json')),
        GPU_label=reader.LABEL,
        GPU_root_admission={'flags':{'default_off':False,'dispatch_admitted':True},'only_extra_field':'root_source_admission',
            'source_closure':'Retain every held source pin; append root review and any explicitly reviewed supplementary metadata. Actual manifest source map is exact AP source map plus actual AP pin.',
            'command':'Exact held command, unchanged 3600s/21 CPU/144 GiB/G2-5 limits.',
            'resource_exception':'Explicit ACTING output quota16→32 GiB and additional32 GiB journal/capture disk reservation. Original numeric2 GiB separate; reserve50 GiB service disk minimum remains.'},
        CPU_root_admission={'original_resources':{'CPU':1,'math_threads':1,'RAM_GiB':2,'worker_seconds':110,'queue_seconds':120},
            'density_tolerances':{'mean_abs':.02,'max_abs':.10},
            'exact_extra_fields_audit':['root_source_admission','GPU_manifest','GPU_admitted_plan'],
            'exact_extra_fields_chunk':['root_source_admission','GPU_manifest','GPU_admitted_plan','observer_audit','attempt_index','call_start','call_count'],
            'exact_extra_fields_join':['root_source_admission','GPU_manifest','GPU_admitted_plan','observer_audit','attempt_index','CURRENT_chunks'],
            'source_closure':'Exact held sources plus held preparation pin plus each declared earned evidence pin; no undeclared additions.',
            'mode_routes':results},
        required_order=['Root source/resource admission of the concrete held v2 GPU packet; no preparation dispatch.',
            'Genuine original GPU C0 with complete attempt(s), unchanged capacity proof and owned service/episode/Docker cleanup.',
            'Bind actual GPU AP/manifest/root review links into held original CPU audit; run exact NEW reader audit, including every actual journal and executed post-fsync native-request marker.',
            'Only actual strict audit C0 derives completed contiguous pending attempt indices/call counts. Prepare bounded eight-call CURRENT chunks from those counts and existing unchanged .02mean/.10max native math.',
            'Only all actual chunks C0 allow original per-attempt join and typed earned prefix handoff. Seeds0/1 are never replayed; remaining seeds stay pending until genuine terminal and CURRENT qualification.'],
        GPU_receipt={'path':str(reader.JOB/'receipt.json'),'sha256':None},
        complete_phase_result={'path':str(reader.JOB/'worker/result.json'),'sha256':None},
        actual_pipeline_quality_performance_or_hardware_limit_authority=False,
        no_GPU_services_or_enqueue_performed=True)
    path=H/(reader.PREFIX+'-root-admission-guide-v3.json')
    with path.open('x') as stream:json.dump(guide,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps({'guide':{'path':str(path),'sha256':reader.sha(path)},'route_proof':{'path':str(output),'sha256':reader.sha(output)},'CPU':result['CPU']}))

if __name__=='__main__':main()

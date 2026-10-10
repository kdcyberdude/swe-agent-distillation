"""Default-off native/private-expand graph1 actor pair over frozen original guards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-private-expand-actor-resume-20261011-'
PREPARATION = HERE / (PREFIX+'preparation-v1.json')
GRAPH = HERE / 'e2b_decode_graph_actor_worker_v2_resume_20261008.py'
GRAPH_SHA = '1cc21b65a54937206808e14c8fb36e93b5f882248c3e20ae04bb00d8a8111792'
RUNTIME = HERE / (PREFIX+'runtime-v1.py')
EXTENSION = RUNTIME.stem+'.PrivateExpandGraphWitness'
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'


def require(ok, message):
    if not ok: raise ValueError(message)


def metadata(ref):
    path=Path(ref['path']);require(path.is_absolute() and path.resolve()==path and not path.is_symlink() and path.stat().st_size<=16*2**20,'Exact bounded root metadata')
    raw=path.read_bytes();require(len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256'],'Exact root metadata pin')
    return json.loads(raw)


def graph_provider():
    raw=GRAPH.read_bytes();require(hashlib.sha256(raw).hexdigest()==GRAPH_SHA,'Frozen original graph worker changed')
    module=ModuleType('_private_e2b_graph_worker');module.__file__=str(GRAPH)
    exec(compile(raw,str(GRAPH),'exec'),vars(module));return module


def packet_rebind(packet,original):
    # Only root-earned process/mount metadata may differ from this retained recipe.
    restored=json.loads(json.dumps(packet))
    restored['graphics_session']=original['graphics_session']
    restored['checkpoint_identity']['stat']=original['checkpoint_identity']['stat']
    restored['actor']['checkpoint_identity']['stat']=original['actor']['checkpoint_identity']['stat']
    require(restored==original,'Only exact current graphics/checkpoint stat rebind; original objective/actor/adapter/RNG/quality/source retained')
    require(packet['checkpoint_identity']==packet['actor']['checkpoint_identity'],'Both actual checkpoint preflights bind same current identity')


def external_owner_contract(rows,boot):
    require(type(rows) is list and len(rows)<=16,'Bounded exact external graphics owner list')
    keys={'pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe'}
    require(all(type(r) is dict and r['gpu']==0 and r['type']=='G' and type(r['pid']) is int and r['pid']>0
        and type(r['identity']) is dict and set(r['identity'])==keys and r['identity']['pid']==r['pid']
        and r['identity']['boot_id']==boot and r['compute_uuids'] in ([],['GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'])
        for r in rows) and len({r['pid'] for r in rows})==len(rows),'Exact current graphics identity; never foreign GPU0 compute')


def current_external_owners(plan,snapshot,processes,identity_reader,compute_reader):
    rows=plan['allowed_external_owners'];external_owner_contract(rows,plan['current_root_boot_id'])
    allowed={r['pid']:r for r in rows}
    actual=[o for o in snapshot['gpus'][0]['owners'] if o['pid'] not in processes]
    require({o['pid'] for o in actual}==set(allowed),'Exact external owner set; no absent or unlisted process')
    compute=compute_reader()
    require(not any(r['uuid']==UUID and r['pid'] not in processes for r in compute['rows']),
        'No foreign CUDA compute on admitted GPU0')
    for owner in actual:
        row=allowed[owner['pid']]
        require(owner['type']=='G' and identity_reader(owner['pid'])==row['identity']
            and {r['uuid'] for r in compute['rows'] if r['pid']==owner['pid']}==set(row['compute_uuids']),
            'Exact external graphics proc/compute UUIDs; reused PID or foreign CUDA rejects')
        if row['compute_uuids']:
            require(plan['graphics_session'] is not None and owner['pid']==plan['graphics_session']['pid'],
                'Only original explicitly verified COMFY may retain excluded-GPU6 compute')


def current_graphics_gate(plan,identity_reader):
    session=plan['graphics_session']
    if session is None:return
    require(identity_reader(session['pid'])=={k:session[k] for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')},
        'Live exact optional graphics epoch differs')


def current_gate(plan,preparation,preparation_ref):
    require(plan['schema']=='e2b_private_registered_expand_actor_pair_plan_v1' and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['arms']==['native','candidate'] and plan['source_preparation']==preparation_ref,
        'Explicit exact source-reviewed private actor pair')
    require(plan['gpus']==[0] and os.environ.get('CUDA_VISIBLE_DEVICES')==UUID,'Exact leased GPU0 only')
    authority=metadata(plan['current_root_authority'])
    require(authority['schema']=='e2b_private_expand_current_boot_root_authority_v1' and authority['root_authorized_once'] is True
        and authority['source_review_passed'] is True and authority['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and authority['source_preparation']==preparation_ref and authority['actor_packet']==plan['original_eight_request_packet']
        and authority['graphics_session']==plan['graphics_session'] and authority['current_checkpoint_and_adapter_authority_complete'] is True
        and authority['current_GPU0_lease_and_owner_admission_complete'] is True
        and authority['allowed_external_owners']==plan['allowed_external_owners'],
        'Fresh current checkpoint/adapter/graphics/lease authority; historical boot cannot admit')
    external_owner_contract(plan['allowed_external_owners'],authority['boot_id'])
    require(plan['source_sha256']=={**preparation['source_sha256'],str(PREPARATION):preparation_ref['sha256']},
        'Exact complete published source map and self pin')
    for name,digest in plan['source_sha256'].items():require(hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,'Current source changed: '+name)
    packet=metadata(plan['original_eight_request_packet'])
    packet_rebind(packet,metadata(preparation['retained_original_packet']))
    require(authority['checkpoint_identity']==packet['checkpoint_identity']
        and authority['full_checkpoint_sha256']==packet['full_checkpoint_sha256']==packet['identity']['base_checkpoint_sha256']
        and authority['adapter']==dict(path=packet['initial_adapter']['path'],sha256=packet['identity']['adapter_sha256'])
        and authority['software_source_sha256']==preparation['source_sha256'],
        'Exact matching current model/adapter/software authority; no unrelated large model receipt')
    for key in ('actual_eight_request_readout','retained_HTTP_request','retained_tokenize'):
        require(plan[key]==preparation['retained_graph_plan'][key],'Exact original request/failure/token identity')
    require(packet['actor_extra_environment']['VLLM_USE_V2_MODEL_RUNNER']=='0'
        and packet['graphics_session']==plan['graphics_session'],'Current original actor classic/graphics contract')
    return authority['boot_id']


def actor_command(graph,packet):
    argv=graph.actor_command(packet,'graph');i=argv.index('--worker-extension-cls')+1
    require(argv[i]==graph.EXTENSION,'One original graph observer extension')
    argv[i]=EXTENSION;return argv


def check_binding(row,arm,require_eligible=False):
    require(row['arm']==arm and row['actual_classic_constructor_seen'] is True and row['immutable_until_process_exit'] is True
        and row['binding_sha256']=='4c623eb61005377688eeacf90df2ab4714abac2d57eb14918ca208e590e6b26c'
        and row['runtime_sha256']==hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),'Private binding source/lifetime/arm')
    require(row['installed'] is (arm=='candidate'),'Actual registered installation state')
    if arm=='candidate':
        require(row['operator']=='vllm_e2b_expand_b1r32_sm120_v1::expand' and type(row['eligible_calls']) is int
            and type(row['native_fallback_calls']) is int and row['native_fallback_calls']>=0,
            'Actual immutable registered op and counters')
        if require_eligible:require(row['eligible_calls']>0,'No eligible captured/private operation was observed')


def fork_source(graph):
    code,prior_seams=graph.fork_source();original=code;seams=[]
    before="'E2B_DECODE_GRAPH_ARM':plan['graph_arm']"
    after=before+",'E2B_PRIVATE_EXPAND_PLAN':str(plan_path),'E2B_PRIVATE_EXPAND_ARM':plan['expand_arm']"
    old_scope='One fresh declared eager/graph actor and original sampler observer, same retained prompt/seed/512 cap/native head/nonzero adapter. Source fork changes only declared graph execution, passive graph/RNG witnesses, resources and request count. No tool episode, reward, learner/update, controlled speed or quality claim.'
    scope='One fresh native/private registered-expand graph1 actor, original prompt/seed/512cap/native head/nonzero adapter/sampler/q/RNG/commit and cleanup guards. Eligible expand arithmetic is the component-supported candidate; native fallback covers other calls. No real episode, reward, K6, learner/update, controlled gain or quality claim.'
    old_live="require(process_identity(plan['graphics_session']['pid'])=={k:plan['graphics_session'][k]\n        for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')},'Live exact graphics epoch differs')"
    old_owners='from e2b_owner_snapshot_v2 import check_owners,process_identity'
    new_owners="from e2b_owner_snapshot_v2 import check_owners as _original_check_owners,process_identity,compute_snapshot\n    def check_owners(parent,indices,baseline,output,*,graphics_exception=None):\n        snapshot,processes=_original_check_owners(parent,indices,baseline,output,graphics_exception=graphics_exception)\n        _current_external_owners(plan,snapshot,processes,process_identity,compute_snapshot)\n        return snapshot,processes"
    old_baseline="baseline=sample(LAB);record['baseline_snapshot']=baseline;process=None"
    new_baseline=old_baseline+"\n    _current_external_owners(plan,baseline,{},process_identity,compute_snapshot)"
    for a,b in ((before,after),(old_scope,scope),("'sampling_arithmetic_changed':False","'sampling_arithmetic_changed':plan['expand_arm']=='candidate'"),
            (old_live,'_current_graphics_gate(plan,process_identity)'),(old_owners,new_owners),(old_baseline,new_baseline)):
        require(code.count(a)==1,'One private actor seam: '+a);code=code.replace(a,b,1);seams.append((a,b))
    inverse=code
    for a,b in reversed(seams):inverse=inverse.replace(b,a,1)
    require(inverse==original,'Whole original graph-source inverse only private environment/metadata and exact external owner set')
    return code,dict(original_graph_worker=str(GRAPH),original_graph_worker_sha256=GRAPH_SHA,
        original_graph_fork_sha256=hashlib.sha256(original.encode()).hexdigest(),private_fork_sha256=hashlib.sha256(code.encode()).hexdigest(),
        prior_graph_seams=prior_seams,private_seams=seams,other_model_head_sampler_normalizer_RNG_commits_unchanged=True,
        eligible_expand_arithmetic_changed=True,actual_actor_numerical_and_quality_held=True)


def run_arm(graph,plan,path,output):
    code,provenance=fork_source(graph)
    def head(fields):
        graph.check_head(fields,'graph');check_binding(fields['private_expand_binding'],plan['expand_arm']);return fields
    def observation(witness,arm):
        result=graph.check_observation(witness,arm)
        check_binding(witness['private_expand_binding'],plan['expand_arm'],require_eligible=plan['expand_arm']=='candidate');return result
    ns=dict(__name__='_private_expand_graph_actor',__file__=str(graph.original.__file__),_check_head=lambda fields,arm:head(fields),
        _check_observation=observation,_actor_command=lambda packet,arm:actor_command(graph,packet),
        _entry_sha=lambda:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),_source_fork=lambda:provenance,
        _current_graphics_gate=current_graphics_gate,_current_external_owners=current_external_owners)
    exec(compile(code,str(graph.original.__file__)+':private-registered-expand-graph1','exec'),ns)
    return ns['run'](plan,path,output)


def run(plan,plan_ref,output):
    prep_raw=PREPARATION.read_bytes();prep_ref=dict(path=str(PREPARATION),bytes=len(prep_raw),sha256=hashlib.sha256(prep_raw).hexdigest());prep=json.loads(prep_raw)
    boot=current_gate(plan,prep,prep_ref);graph=graph_provider()
    allocation=sorted(os.sched_getaffinity(0))
    require(plan['budget']==graph.BUDGET and plan['graph_configuration']==graph.GRAPH_CONFIG and plan['pair_external_seconds']==480
        and len(allocation)==3,'Original 3CPU/50GiB/240s-perarm graph1 pair bound')
    require(output.is_absolute() and output.resolve()==output and not output.exists(),'Fresh absolute actor pair output')
    output.mkdir();graph.write(output/'executed-pair-plan.json',plan);started=time.monotonic()
    record=dict(schema='e2b_private_registered_expand_actor_pair_runtime_v1',plan=plan_ref,current_boot_id=boot,arms=[],
        performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False,genuine_learner=False,automatic_promotion=False)
    try:
        for arm in ('native','candidate'):
            require(time.monotonic()-started+240<=480,'Complete bounded next arm required')
            arm_plan={**plan,'schema':'e2b_decode_graph_actor_plan_v1','private_expand_schema':'e2b_private_registered_expand_arm_v1',
                'graph_arm':'graph','expand_arm':arm,'arms':['original'],'current_root_boot_id':boot}
            path=output/(arm+'.plan.json');graph.write(path,arm_plan)
            child=output/arm;code=run_arm(graph,arm_plan,path,child)
            row=graph.read(child/'decode-graph-actor.json');record['arms'].append(dict(arm=arm,exit_code=code,
                result_path=str(child/'decode-graph-actor.json'),result_sha256=graph.sha(child/'decode-graph-actor.json')))
            os.sched_setaffinity(0,allocation)
            require(code==0 and row['status']=='SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED','Actual original request/graph/sampling/cleanup guards failed')
        record['status']='NATIVE_PRIVATE_GRAPH1_ACTOR_SCREEN_RETAINED'
    except BaseException as error:record.update(status='FAILURE_RETAINED',error=repr(error))
    finally:
        os.sched_setaffinity(0,allocation)
        record['wall_seconds']=time.monotonic()-started;graph.write(output/'private-expand-actor-pair.json',record)
    require('torch' not in sys.modules and 'vllm' not in sys.modules,'Parent imported actor framework')
    return 0 if record['status']=='NATIVE_PRIVATE_GRAPH1_ACTOR_SCREEN_RETAINED' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan');p.add_argument('--plan-sha');p.add_argument('--output');args=p.parse_args()
    if not args.run:
        require(not args.plan and not args.plan_sha and not args.output,'Default-off has no actor inputs')
        print(json.dumps(dict(dispatch_admitted=False,GPU_calls=0,framework_imports=0,HTTP_calls=0)));return
    require(args.plan and Path(args.plan).is_absolute() and args.plan_sha and args.output,'Absolute exact root plan/output')
    ref=dict(path=args.plan,bytes=Path(args.plan).stat().st_size,sha256=args.plan_sha)
    plan=metadata(ref);raise SystemExit(run(plan,ref,Path(args.output)))


if __name__=='__main__':main()

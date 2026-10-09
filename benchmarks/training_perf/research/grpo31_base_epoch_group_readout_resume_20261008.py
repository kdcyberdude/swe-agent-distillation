"""Default-off strict seed1 readout and passive case/CURRENT epoch export."""
import ast
import copy
import hashlib
from pathlib import Path
import resource
import signal

import grpo31_genuine_readout_v4_resume_20261008 as prior

PRIOR=Path(prior.__file__).resolve()
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='bd90448be396ff738bb26fcd4feb8af624d696d781c7ac58b99ed67bdcaa8827':
    raise ValueError('Frozen all-row genuine reader changed')
service_affinity_gate=prior.service_affinity_gate
episode_affinity_gate=prior.episode_affinity_gate
numeric_episode_gate=prior.numeric_episode_gate

_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v6':'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed1_resume_20261008_v2',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v6.json':'grpo31-base-epoch-group-seed1-resume-20261008-admitted-plan-v2.json',
    'grpo31-genuine-episode-resume-20261008-preparation-v5.json':'grpo31-base-epoch-group-seed1-resume-20261008-preparation-v1.json',
    'grpo31-genuine-episode-resume-20261008-manifest-preparation-v5.json':'grpo31-base-epoch-group-seed1-resume-20261008-manifest-preparation-v1.json',
    'grpo31-genuine-episode-resume-20261008-readout-preparation-v4.json':'grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v1.json',
    'grpo31_genuine_supervisor_v5_resume_20261008.py':'grpo31_base_epoch_group_supervisor_resume_20261008.py'}
SEAMS={name:0 for name in REPLACEMENTS};SEAMS.update(index_manifest=0,index_result=0,index_rows=0,index_seeds=0,repair_witness=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Compare) and ast.unparse(node)=="manifest['bounded_attempt_index'] == 0":
        node.comparators[0].value=1;SEAMS['index_manifest']+=1
    if isinstance(node,ast.Compare) and ast.unparse(node)=="actual['rollout_index'] == 0":
        node.comparators[0].value=1;SEAMS['index_result']+=1
    if isinstance(node,ast.Subscript) and ast.unparse(node)=="manifest['episodes'][0]":
        node.slice.value=1;SEAMS['index_rows']+=1
    if isinstance(node,ast.Subscript) and ast.unparse(node)=="plan['seeds'][0]":
        node.slice.value=1;SEAMS['index_seeds']+=1
    if isinstance(node,ast.Compare) and ast.unparse(node)=="episode['source_function_code_unchanged'] is True":
        replacement=ast.parse("episode['source_function_code_unchanged'] is False and episode['canonical_validator_kwdefaults_repaired'] is True and episode['original_run_attempt_code_unchanged'] is True and episode['original_validator_AST_exact_after_repair_removal'] is True and episode['case_CURRENT_export_required_before_partial_handoff'] is True",mode='eval').body
        node.__class__=ast.BoolOp;node.__dict__.clear();node.__dict__.update(replacement.__dict__);SEAMS['repair_witness']+=1
if not (all(SEAMS[key]==1 for key in REPLACEMENTS) and all(SEAMS[key]==1 for key in
    ('index_manifest','index_result','index_rows','repair_witness')) and SEAMS['index_seeds']==4):
    raise ValueError('Exact seed1 strict readout metadata seams changed: '+str(SEAMS))
_core=ast.Module(body=[n for n in _tree.body if not (isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")],type_ignores=[])
exec(compile(ast.fix_missing_locations(_core),__file__,'exec'),globals())
ADMITTED=HERE/'grpo31-base-epoch-group-seed1-resume-20261008-readout-admitted-plan-v2.json'
_assess=assess


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def observe(assess_body,authority,reader_namespace):
    """Two restored passive wrappers retain original returned objects only."""
    oldread=reader_namespace['read'];oldverify=authority.verify_call;episodes=[];calls=[]
    def read_episode(path):
        value=oldread(path)
        if Path(path).name=='bounded-episode-result.json':episodes.append(value['result'])
        return value
    def verify(binding,case,http_spec,capacity_spec=None):
        value=oldverify(binding,case,http_spec,capacity_spec)
        calls.append(dict(case=case,binding_sha256=digest(binding),http=http_spec,capacity=capacity_spec,verified=value))
        return value
    try:
        reader_namespace['read']=read_episode;authority.verify_call=verify
        result=assess_body()
    finally:reader_namespace['read']=oldread;authority.verify_call=oldverify
    require(reader_namespace['read'] is oldread and authority.verify_call is oldverify and len(episodes)==1,
        'Both original methods restored, exactly one original complete episode')
    return result,episodes[0],calls


def assess_export(spec):
    import grpo31_genuine_authority_v2_resume_20261008 as authority
    import grpo31_base_epoch_group_supervisor_resume_20261008 as supervisor
    import grpo31_base_epoch_group_v2_resume_20261008 as binder
    result,episode,calls=observe(_assess,authority,globals())
    plan=read(GPU_PLAN);partial=supervisor.partial_gate(plan)
    require(read(JOB/'worker/prior-partial-handoff.json')==partial,'Actual seed1 prelaunch prior partial handoff differs')
    binding=result['binding']
    value=dict(schema='grpo31_archived_BASE_case_CURRENT_export_v1',status='ORIGINAL_BASE_CASE_CURRENT_EXPORTED',
        attempt_index=1,seed=plan['seeds'][1],instance_id=plan['task']['instance_id'],policy=binding['policy'],
        binding=binding,binding_sha256=digest(binding),episode=episode,calls=calls,canonical_readout_result=result,
        prior_partial_group=plan['prior_partial_group'],source_sha256=spec['source_sha256'],plan_sha256=sha(args_plan),
        same_attempt_counted_once=True,passive_wrappers_restored=True,new_HTTP_requests=0,new_rollouts=0,new_optimizer_steps=0,
        original_GPU_receipt_status='COMPLETED_ORIGINAL_SEED1_EPISODE_DIAGNOSTIC',original_GPU_completion_promoted=False,
        summary_calls=len(episode['request_ids'])-len(calls),summary_density_qualified=False,
        K6_admission=False,optimizer_admission=False,full_cycle_admission=False,quality_admission=False,automatic_promotion=False,
        CPU_export_scope='Only original successful seed1 objects are retained; CPU export creates no new rollouts. Actual GPU attempt1 retained independently of archived attempt0.',
        density_scope='All ACTING CURRENT-native selected actions from unchanged original authority. Shared backbone; independent full-policy forward and SUMMARY-head density not claimed.')
    binder.validate_attempt(value,1,binding['policy'],plan['task']['instance_id'])
    prior_group=read(plan['prior_partial_group']['path'])
    require(binding['policy']==prior_group['per_attempt_epochs'][0]['binding']['policy']
        and binder.epoch_identity(binding)!=binder.epoch_identity(prior_group['per_attempt_epochs'][0]['binding']),
        'Same original BASE policy, explicitly distinct fresh seed1 owner epoch required')
    require(len(calls)==result['all_agent_calls']==episode['all_agent_calls']
        and sum(len(c['case']['generated']) for c in calls)==result['all_agent_actions']==episode['all_agent_actions'],
        'Every new original case/CURRENT action exported once')
    return value


def admission(actual,prepared,path):
    require(Path(path).resolve()==ADMITTED and actual['dispatch_admitted'] is True and actual['default_off'] is False
        and set(actual)-set(prepared)=={'root_source_admission'},'Explicit exact root CPU seed1 admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','source_sha256','GPU_manifest','GPU_admitted_plan'):
            require(actual[key]==value,'Protected seed1 CPU prespec changed: '+key)
    require(prepared['GPU_manifest'] is None and prepared['GPU_admitted_plan'] is None,
        'Prospective actual GPU bindings must be filled only by root admission')
    pin(actual['GPU_manifest']);pin(actual['GPU_admitted_plan']);pin(actual['root_source_admission'])
    wanted={**prepared['source_sha256'],str(CPU_PREP):sha(CPU_PREP),
        **{actual[k]['path']:actual[k]['sha256'] for k in ('GPU_manifest','GPU_admitted_plan','root_source_admission')}}
    require(actual['source_sha256']==wanted,'Exact CPU source closure including actual root GPU evidence required')
    for path,value in wanted.items():require(sha(path)==value,'Frozen seed1 CPU source changed: '+path)


def main():
    global args_plan,args_output
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"payload_reads":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    def alarm(signum,frame):raise TimeoutError('Original110s strict seed1 CPU readout cap exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,110)
    require(args.output.resolve().parent==HERE and not args.output.exists(),'Append-only research export output required')
    spec=read(args.plan);admission(spec,read(CPU_PREP),args.plan);args_plan=args.plan;args_output=args.output
    result=assess_export(spec)
    require(not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')),
        'Readout remains stdlib-only')
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,services=0,framework_imports=0)
    require(result['CPU_resources']['wall_seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Strict CPU budget exceeded')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],calls=len(result['calls']),actions=result['episode']['all_agent_actions'],optimizer_admission=False)))


if __name__=='__main__':main()

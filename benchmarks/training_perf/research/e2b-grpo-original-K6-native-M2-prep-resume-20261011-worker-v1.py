"""Default-off native eager M2 screen, retaining the original actor lifecycle."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-original-K6-native-M2-prep-resume-20261011-'
PREPARATION = HERE/(PREFIX+'preparation-v1.json')
ORIGINAL = HERE/'e2b_observer_actor_screen_v2_resume_20261008.py'
ORIGINAL_SHA = 'ceb7de59fcf59d6cf20a4012ce6ea2b7bbf5b8ddc5927a643799ae49219b2ccb'
OWNER = HERE/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py'
OWNER_SHA = '2625e8dba6130a15f68eaa9976a0775a9ee630b4fd8551ea45749fd4f9098214'
BUDGET = dict(CPU_threads=3, actor_threads=2, parent_threads=1, RAM_GiB=50, GPU_added_MiB=30000,
    worker_seconds=230, external_seconds=240, actor_ready_seconds=90, request_timeout_seconds=60, cleanup_reserve_seconds=10)


def require(ok, message):
    if not ok: raise ValueError(message)


def load(path, digest=None):
    raw = path.read_bytes()
    require(digest is None or hashlib.sha256(raw).hexdigest() == digest, 'Exact frozen provider '+str(path))
    module = ModuleType('_e2b_M2_'+path.stem); module.__file__=str(path)
    exec(compile(raw, str(path), 'exec'), vars(module)); return module


def authority_provider():
    module = load(OWNER, OWNER_SHA); source = OWNER.read_text()
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'current_gate')
    original = ast.get_source_segment(source, function); changed = original
    seams = [("plan['schema']=='e2b_private_registered_expand_actor_pair_plan_v1'", "plan['schema']=='e2b_original_K6_native_M2_plan_v1'"),
        ("plan['arms']==['native','candidate']", "plan['arms']==['native_M2']")]
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique current-authority cohort seam'); changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams): inverse=inverse.replace(after,before,1)
    require(inverse == original, 'Whole original current authority inverse')
    module.PREPARATION=PREPARATION
    exec(compile(changed, str(OWNER)+':native-M2-cohort-only', 'exec'), vars(module))
    return module


def controller():
    return load(HERE/(PREFIX+'controller-v1.py'))


def actor_command(packet):
    original=load(ORIGINAL,ORIGINAL_SHA); argv=original.actor_command(packet)
    i=argv.index('--worker-extension-cls')+1
    require(argv[i]=='e2b_batched_sampler_observer_resume_20261008.ObserverScreenWitness'
        and argv.count('--enforce-eager') == 1 and '--compilation-config' not in argv
        and argv[argv.index('--max-num-seqs')+1]=='6', 'Original native eager capacity/argv')
    argv[i]=PREFIX+'runtime-v1.NativeM2Witness'
    return argv


def m2_screen(plan, rpc, http, output, runtime, API_pid, gate):
    ctl=controller(); rows=ctl.operands()
    require(runtime['native_M2']['provider_sha256'] == plan['source_sha256'][str(HERE/(PREFIX+'provider-v1.py'))],
        'Exact actual native M2 provider')
    reset, raw, status=http('/reset_prefix_cache',{},10)
    require(status==200 and reset.get('success') is True,'Original quiet native prefix reset')
    originals=[]
    for row in rows:
        body=json.loads(row['request_utf8']); token, raw, status=http('/tokenize',{k:body[k] for k in ('model','messages','tools')},30)
        require(status==200 and token['tokens']==row['prompt_ids'] and token['count']==1302,'Both exact original prompts')
        originals.append(body)
    ids=[r['external_request_id'] for r in rows]
    armed=False
    try:
        result=rpc('e2b_begin_m2_distribution_witness',[ctl.specs(rows,plan['adapter_directory'])],output/'M2.arm.json')
        require(result['armed'] is True and result['worker_pid']==runtime['worker_pid'],'Current indexed native witness')
        armed=True
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(http,'/v1/chat/completions',body,60) for body in originals]
            returned=[future.result(timeout=65) for future in futures]
        require(all(status==200 for _,_,status in returned),'Both original concurrent native responses')
        witness=rpc('e2b_take_m2_distribution_witness',[ids],output/'M2.sampler.json');armed=False
        responses=[value for value,_,_ in returned];terminals=[]
        for row in rows:
            path=output/'engine-terminals'/(row['external_request_id']+'.json')
            require(path.stat().st_size<=2**21,'Bounded original native terminal')
            terminal=json.loads(path.read_bytes())
            require(terminal['API_server_pid']==API_pid and terminal['observer_source_sha256']==
                plan['source_sha256'][str(HERE/'e2b_actor_chat_entry_v1.py')], 'Actual native terminal process/source')
            terminals.append(terminal)
        decision=ctl.verify(witness,rows,responses,terminals,runtime['worker_pid'])
        value=dict(schema='e2b_original_K6_native_M2_request_readout_v1',decision=decision,HTTP=responses,
            native_terminals=terminals,witness=witness,observer_overhead_included=True)
        data=(json.dumps(value,allow_nan=False)+'\n').encode();require(len(data)<=16*2**20,'Native M2 aggregate report cap')
        with (output/'M2.requests.json').open('xb') as stream:stream.write(data)
        require(decision['native_M2_progress_screen_passed'], 'Actual simultaneous committed decode rows0/1 required')
        gate();return [dict(K6_index=i,completion_tokens=len(t['token_ids'])) for i,t in enumerate(terminals)]
    finally:
        if armed:
            rpc('e2b_take_m2_distribution_witness',[ids],output/'M2.failed-disarm.json')


def fork_source():
    original=ORIGINAL.read_bytes();require(hashlib.sha256(original).hexdigest()==ORIGINAL_SHA,'Original owned actor lifecycle')
    text=original.decode();changes=[]
    tree=ast.parse(text); budget=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUDGET' for t in n.targets))
    start=text.index('            for arm in ARMS:'); end=text.index("            record['status']='THREE_ARM_OBSERVER_REPLAY_RETAINED'",start)
    block=text[start:end]
    old_live="require(process_identity(plan['graphics_session']['pid'])=={k:plan['graphics_session'][k]\n        for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')},'Live exact graphics epoch differs')"
    owner_import='from e2b_owner_snapshot_v2 import check_owners,process_identity'
    owner_after="from e2b_owner_snapshot_v2 import check_owners as _original_check_owners,process_identity,compute_snapshot\n    def check_owners(parent,indices,baseline,output,*,graphics_exception=None):\n        snapshot,processes=_original_check_owners(parent,indices,baseline,output,graphics_exception=graphics_exception)\n        _current_external_owners(plan,snapshot,processes,process_identity,compute_snapshot)\n        return snapshot,processes"
    comparisons="record['committed_token_and_q_exact_across_arms']=all(a['token_ids']==record['arms'][0]['token_ids']\n                and a['raw_q']==record['arms'][0]['raw_q'] for a in record['arms'])"
    pairs=[("ARMS=['original','cached_legacy','batched']","ARMS=['native_M2']"),
        (ast.get_source_segment(text,budget),'BUDGET='+repr(BUDGET)),
        ("plan['schema']=='e2b_observer_actor_screen_plan_v1'","plan['schema']=='e2b_original_K6_native_M2_plan_v1'"),
        ('len(os.sched_getaffinity(0))==5','len(os.sched_getaffinity(0))==3'),
        ('allocation[:4];parent_cores=allocation[4:]','allocation[:2];parent_cores=allocation[2:]'),
        (old_live,'_current_graphics_gate(plan,process_identity)'),(owner_import,owner_after),
        ("baseline=sample(LAB);record['baseline_snapshot']=baseline;process=None","baseline=sample(LAB);record['baseline_snapshot']=baseline;process=None\n    _current_external_owners(plan,baseline,{},process_identity,compute_snapshot)"),
        ("from e2b_batched_sampler_observer_resume_20261008 import validate_committed","# Indexed native commitment is checked by the source-pinned M2 controller."),
        ('argv=actor_command(packet)','argv=_actor_command(packet)'),
        ("'PYTHONDONTWRITEBYTECODE':'1'","'PYTHONDONTWRITEBYTECODE':'1','E2B_NATIVE_M2_ADMITTED':'1',\n            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'"),
        ('time.monotonic()+75','time.monotonic()+90'),
        ("rpc('e2b_cycle_runtime_witness_v1',[]","rpc('e2b_native_m2_head',[]"),
        (block,"            record['arms']=_m2_screen(plan,rpc,http,output,runtime,process.pid,gate)\n"),
        (comparisons,"record['committed_token_and_q_exact_across_arms']=None;record['batching_cohort']='Original K6 indices0/1 first ACTING, native eager M2; separate from graph1 serial timing'"),
        ("'entry_sha256':sha(__file__)","'entry_sha256':_entry_sha()"),
        ("'status']='THREE_ARM_OBSERVER_REPLAY_RETAINED'","'status']='NATIVE_M2_REQUESTS_RETAINED'"),
        ("record['status']=='THREE_ARM_OBSERVER_REPLAY_RETAINED'","record['status']=='NATIVE_M2_REQUESTS_RETAINED'"),
        ("output/'observer-actor-screen.json'","output/'native-M2-actor.json'"),
        ("Same retained real firstchat prompt/seed/512 cap, original actor/adapter, observer-only arms. No tool episode, real reward, K6, learner/update or cycle latency. Prefix resets do not remove JIT/thermal/sharedhost order confounding; timings diagnostic only.",
         "Two exact original K6 first ACTING bodies/seeds, native eager indexed q/RNG/commit observer; original model/head/adapter/owned lifecycle. M2 is measured by actual simultaneous committed decode. No full K6/tool/reward/learner/quality/gain claim.")]
    changed=text
    for before,after in pairs:
        require(changed.count(before)==1,'One declared native M2 lifecycle seam: '+before[:70])
        changed=changed.replace(before,after,1);changes.append((before,after))
    inverse=changed
    for before,after in reversed(changes):
        require(inverse.count(after)==1,'One exact native M2 inverse');inverse=inverse.replace(after,before,1)
    require(inverse==text,'Whole native lifecycle inverse; lease/stop/resource/header guards retained')
    return changed, changes


def run(plan, plan_ref, output):
    allocation=sorted(os.sched_getaffinity(0));require(len(allocation)==3,'Three original inherited CPU cores')
    owner=authority_provider(); raw=PREPARATION.read_bytes()
    prep=json.loads(raw);ref=dict(path=str(PREPARATION),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    boot=owner.current_gate(plan,prep,ref)
    require(plan['native_M2_operands']==prep['operands'] and plan['budget']==BUDGET and plan['arms']==['native_M2'] and plan['adapter_directory']==
        owner.metadata(plan['original_eight_request_packet'])['initial_adapter']['directory'],'Exact original native bound/adapter')
    current=dict(plan,current_root_boot_id=boot)
    code,seams=fork_source(); ns=dict(__name__='_private_original_native_M2_actor',__file__=str(ORIGINAL),
        _current_graphics_gate=owner.current_graphics_gate,_current_external_owners=owner.current_external_owners,
        _actor_command=actor_command,_m2_screen=m2_screen,_entry_sha=lambda:hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    exec(compile(code,str(ORIGINAL)+':native-M2-observer-cohort','exec'),ns)
    try:return ns['run'](current,Path(plan_ref['path']),output)
    finally:
        os.sched_setaffinity(0,allocation)
        require('torch' not in sys.modules and 'vllm' not in sys.modules,'Parent imported actor framework')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan');parser.add_argument('--plan-sha');parser.add_argument('--output');args=parser.parse_args()
    if not args.run:
        require(not any((args.plan,args.plan_sha,args.output)),'Default off has no actor input')
        print(json.dumps(dict(default_off=True,GPU_calls=0,HTTP_calls=0,framework_imports=0)));return
    require(args.plan and Path(args.plan).is_absolute() and args.plan_sha and args.output,'Exact absolute root-admitted plan/output')
    owner=authority_provider();ref=dict(path=args.plan,bytes=Path(args.plan).stat().st_size,sha256=args.plan_sha)
    plan=owner.metadata(ref);raise SystemExit(run(plan,ref,Path(args.output)))


if __name__=='__main__':main()

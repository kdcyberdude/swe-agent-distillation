"""Default-off fresh serial eager/graph1 actor requests; no learner or episode."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from datetime import datetime,timezone

import e2b_observer_actor_screen_v2_resume_20261008 as original

HERE,ROOT,UUID=original.HERE,original.ROOT,original.UUID
require,sha,read,pin,write=original.require,original.sha,original.read,original.pin,original.write
SOURCE_SHA='ceb7de59fcf59d6cf20a4012ce6ea2b7bbf5b8ddc5927a643799ae49219b2ccb'
GRAPH_CONFIG={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1],
    'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}
BUDGET={'CPU_threads':3,'actor_threads':2,'parent_threads':1,'RAM_GiB':50,'GPU_added_MiB':30000,
    'worker_seconds':230,'external_seconds':240,'actor_ready_seconds':90,
    'request_timeout_seconds':60,'cleanup_reserve_seconds':10}
EXTENSION='e2b_decode_graph_actor_runtime_v2_resume_20261008.GraphActorWitness'


def actor_command(packet,arm):
    require(arm in ('eager','graph'),'Declared eager/graph arm required')
    argv=original.actor_command(packet)
    i=argv.index('--worker-extension-cls')+1
    require(argv[i]=='e2b_batched_sampler_observer_resume_20261008.ObserverScreenWitness','Frozen original observer route differs')
    argv[i]=EXTENSION
    require(argv.count('--enforce-eager')==1 and '--compilation-config' not in argv,'Unique original eager flag required')
    if arm=='graph':argv.remove('--enforce-eager');argv+=['--compilation-config',json.dumps(GRAPH_CONFIG,separators=(',',':'))]
    return argv


def check_head(fields,arm):
    path=HERE/'e2b_cycle_runtime_witness_v1.py';tree=ast.parse(path.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check_realized')
    code=ast.get_source_segment(path.read_text(),function)
    before="and fields['classic_runner'] and fields['enforce_eager']"
    require(code.count(before)==1,'Original head scope seam differs')
    code=code.replace(before,"and fields['classic_runner'] and fields['enforce_eager'] is (arm == 'eager')")
    code=code.replace('def check_realized(fields):','def check_realized(fields,arm):',1)
    ns={'require':require};exec(compile(code,__file__+':same-native-head-policy','exec'),ns);ns['check_realized'](fields,arm)
    graph=fields['decode_graph']
    require(graph['arm']==arm and graph['breakable']=='0' and graph['estimate_applied']=='1'
        and graph['startup_observer_restored'] is True
        and graph['observer_source_sha256']==sha(HERE/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'),
        'Graph startup environment/source/observer restoration differs')
    if arm=='graph':
        require(graph['compilation_mode']==0 and graph['cudagraph_mode']=='FULL_DECODE_ONLY' and graph['capture_sizes']==[1]
            and graph['max_capture_size']==1 and graph['specialize_lora'] is True and graph['warmups']==1
            and graph['max_loras']==1 and graph['specialize_active_lora'] is False,'Graph1 configuration differs')
        calls=graph['startup_observations']
        require(len(calls)==2 and {r['method'] for r in calls}=={'profile_cudagraph_memory','capture_model'}
            and all(r['original_called_once'] is True and type(r['returned_bytes']) is int and r['returned_bytes']>=0 for r in calls)
            and any(r['method']=='capture_model' and r['returned_bytes']>0 for r in calls)
            and graph['memory_estimate_bytes']==next(r['returned_bytes'] for r in calls if r['method']=='profile_cudagraph_memory'),
            'Actual graph estimate/capture return evidence required')
    else:require(graph['cudagraph_mode']=='NONE','Eager control configured graph route')
    require(type(graph['KV_num_blocks']) is int and graph['KV_num_blocks']>0 and graph['KV_group_block_sizes']
        and all(type(n) is int and n>0 for n in graph['KV_group_block_sizes']),'Actual KV geometry absent')
    return fields


def check_observation(witness,arm):
    obs=witness['decode_graph_observation'];count=witness['all_sampled_calls_recorded']
    require(obs['arm']==arm and obs['source_sha256']==sha(HERE/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py')
        and obs['observer_changes_rng_or_model_arithmetic'] is False and obs['observed_tensor_clones']==0
        and all(obs[k] is True for k in ('model_forward_restored','wrapper_call_restored','replay_restored','native_sampler_restored')),
        'Actual graph observer source/restoration differs')
    forwards,rng,wrappers=obs['forwards'],obs['RNG'],obs['wrappers']
    require(len(forwards)==len(rng)==count and 0<count<=544,'Complete forward/RNG/sampler coverage differs')
    for index,(f,r) in enumerate(zip(forwards,rng)):
        require(f['model_call_index']==r['model_call_index']==r['sampler_call_index']==index
            and f['request_id']==witness['internal_engine_request_id'] and f['num_reqs']==1
            and f['lora_id']==1 and f['active_lora_ids']==[1] and r['native_sampler_called_once'] is True,
            'Actual request/LoRA/model-to-sampler binding differs')
        require(all(len(r[k])==1 and r[k][0]['row']==0 and r[k][0]['initial_seed']==731731
            and r[k][0]['state_bytes']>0 and len(r[k][0]['state_sha256'])==64 for k in ('before','after')),
            'Every actual seeded generator state required')
        prefill=f['computed_tokens']<f['prompt_tokens'];desc=f['descriptor']
        require(desc is not None and desc['num_tokens']>0,'Actual unpadded forward geometry absent')
        if arm=='eager' or prefill:require(f['runtime_mode']=='NONE','Original prefill/eager route became graph')
        else:require(f['runtime_mode']=='FULL' and desc=={'num_tokens':1,'num_reqs':1,'uniform':True,'has_lora':True,'num_active_loras':2},
            'Actual decode LoRA2 graph key differs')
    require(any(f['computed_tokens']<f['prompt_tokens'] for f in forwards),'Original eager prefill not observed')
    actual=sum(w['actual_replay_calls'] for w in wrappers)
    require(actual==obs['actual_replay_calls'],'Actual replay call count differs')
    if arm=='graph':
        require(len(wrappers)==count and actual>0,'Graph wrapper/replay not executed')
        addresses=[]
        for f,w in zip(forwards,wrappers):
            require(w['model_call_index']==f['model_call_index'] and w['runtime_mode']==f['runtime_mode']
                and w['wrapper_mode']=='FULL' and w['descriptor']==f['descriptor'],'Actual installed wrapper/context differs')
            if f['runtime_mode']=='FULL':
                require(w['entry_graph_existed'] is True and w['actual_replay_calls']==1 and w['input_tensor_addresses'],
                    'FULL was configured without one actual native replay')
                addresses.append(w['input_tensor_addresses'])
            else:require(w['actual_replay_calls']==0,'Prefill replayed graph')
        require(all(a==addresses[0] for a in addresses),'Captured decode input addresses changed')
    else:require(not wrappers and actual==0,'Original eager control replayed a graph')
    return {'actual_model_calls':count,'actual_replays':actual,'all_rng_calls_bound':True,
        'actual_LoRA_key_observed':arm=='graph','prefill_eager_observed':True,'restored':True}


def fork_source():
    require(sha(original.__file__)==SOURCE_SHA,'Frozen original observer worker changed')
    code=Path(original.__file__).read_text();seams=[]
    changes=[
        ("ARMS=['original','cached_legacy','batched']","ARMS=['original']"),
        (repr(original.BUDGET),repr(BUDGET)),
        ("plan['schema']=='e2b_observer_actor_screen_plan_v1'","plan['schema']=='e2b_decode_graph_actor_plan_v1'"),
        ("len(os.sched_getaffinity(0))==5","len(os.sched_getaffinity(0))==3"),
        ("allocation[:4];parent_cores=allocation[4:]","allocation[:2];parent_cores=allocation[2:]"),
        ("from e2b_cycle_runtime_witness_v1 import check_realized","check_realized=lambda fields:_check_head(fields,plan['graph_arm'])"),
        ("argv=actor_command(packet)","argv=_actor_command(packet,plan['graph_arm'])"),
        ("'PYTHONDONTWRITEBYTECODE':'1'","'PYTHONDONTWRITEBYTECODE':'1','E2B_DECODE_GRAPH_ARM':plan['graph_arm'],\n            'VLLM_USE_BREAKABLE_CUDAGRAPH':'0','VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS':'1',\n            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'"),
        ("time.monotonic()+75","time.monotonic()+90"),
        ("rpc('e2b_cycle_runtime_witness_v1',[]","rpc('e2b_decode_graph_head',[]"),
        ("prompt=tokenized['tokens'];prompt_sha=","require(len(tokenized['tokens'])+512<=32768,'Original context/generation capacity exceeded')\n            prompt=tokenized['tokens'];prompt_sha="),
        ("validate_committed(witness)","validate_committed(witness);_check_observation(witness,plan['graph_arm'])"),
        ("'schema':'e2b_observer_actor_screen_runtime_v1'","'schema':'e2b_decode_graph_actor_runtime_v1','graph_arm':plan['graph_arm']"),
        ("'entry_sha256':sha(__file__)","'entry_sha256':_entry_sha()"),
        ("'sampling_arithmetic_changed':False", "'sampling_arithmetic_changed':False,'source_fork':_source_fork()"),
        ("'status']='THREE_ARM_OBSERVER_REPLAY_RETAINED'","'status']='SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED'"),
        ("record['status']=='THREE_ARM_OBSERVER_REPLAY_RETAINED'","record['status']=='SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED'"),
        ("output/'observer-actor-screen.json'","output/'decode-graph-actor.json'"),
        ("Same retained real firstchat prompt/seed/512 cap, original actor/adapter, observer-only arms. No tool episode, real reward, K6, learner/update or cycle latency. Prefix resets do not remove JIT/thermal/sharedhost order confounding; timings diagnostic only.",
         "One fresh declared eager/graph actor and original sampler observer, same retained prompt/seed/512 cap/native head/nonzero adapter. Source fork changes only declared graph execution, passive graph/RNG witnesses, resources and request count. No tool episode, reward, learner/update, controlled speed or quality claim."),
    ]
    # BUDGET is formatted across three lines in the frozen worker.
    tree=ast.parse(code);node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BUDGET' for t in n.targets))
    changes[1]=(ast.get_source_segment(code,node),'BUDGET='+repr(BUDGET))
    for before,after in changes:
        require(code.count(before)==1,'Unique actor-only seam changed: '+before);code=code.replace(before,after,1);seams.append((before,after))
    return code,seams


def run_arm(plan,plan_path,output):
    code,seams=fork_source();fork={'original_path':str(Path(original.__file__)), 'original_sha256':SOURCE_SHA,
        'fork_sha256':hashlib.sha256(code.encode()).hexdigest(),'seams':[[a,b] for a,b in seams],
        'math_and_sampler_sources_unchanged':True,'graph_body_execution_changes_declared':True}
    ns={'__name__':'_bounded_decode_graph_actor_fork','__file__':str(Path(original.__file__)),
        '_check_head':check_head,'_check_observation':check_observation,'_actor_command':actor_command,
        '_entry_sha':lambda:sha(__file__),'_source_fork':lambda:fork}
    exec(compile(code,str(original.__file__)+':decode-graph-observer-only','exec'),ns)
    return ns['run'](plan,plan_path,output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:print(json.dumps({'dispatch_admitted':False,'GPU_calls':0,'HTTP_calls':0,'framework_imports':0}));return
    require(a.plan and a.output and not a.output.exists(),'Fresh root-admitted output required');plan=read(a.plan)
    require(plan['schema']=='e2b_decode_graph_actor_pair_plan_v1' and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['pair_external_seconds']==480 and plan['budget']==BUDGET
        and plan['graph_configuration']==GRAPH_CONFIG,'Root serial pair contract differs')
    for path,d in plan['source_sha256'].items():require(sha(path)==d,'Frozen source differs: '+path)
    allocation=sorted(os.sched_getaffinity(0));require(len(allocation)==3,'Three inherited CPU cores required')
    a.output.mkdir();write(a.output/'executed-pair-plan.json',plan);began=time.monotonic()
    record={'schema':'e2b_decode_graph_actor_pair_runtime_v1','plan_sha256':sha(a.plan),'entry_sha256':sha(__file__),
        'status':'starting','arms':[],'allocated_cores':allocation,'budget':BUDGET,'pair_external_seconds':480,
        'performance_qualified':False,'quality_qualified':False,'whole_cycle_qualified':False,'automatic_promotion':False}
    try:
        for arm in ('eager','graph'):
            require(time.monotonic()-began+240<=480,'Pair remaining lifetime cannot admit another complete arm')
            arm_plan={**plan,'schema':'e2b_decode_graph_actor_plan_v1','graph_arm':arm,'arms':['original']}
            path=a.output/(arm+'.plan.json');write(path,arm_plan);start=time.monotonic()
            start_utc=datetime.now(timezone.utc).isoformat();code=run_arm(arm_plan,path,a.output/arm)
            elapsed=time.monotonic()-start;record['arms'].append({'arm':arm,'seconds':elapsed,'exit_code':code,
                'start_monotonic':start,'finish_monotonic':time.monotonic(),'start_UTC':start_utc,
                'finish_UTC':datetime.now(timezone.utc).isoformat(),'plan_path':str(path),'plan_sha256':sha(path),
                'runtime_path':str(a.output/arm/'decode-graph-actor.json'),
                'runtime_sha256':sha(a.output/arm/'decode-graph-actor.json')})
            os.sched_setaffinity(0,allocation);require(code==0 and elapsed<=240,'Arm failed/cost cap; preserve without promoting')
        require(time.monotonic()-began<=480,'Pair cost cap exceeded')
        record['status']='BOTH_FRESH_ACTOR_ARMS_RETAINED'
    except Exception as error:record.update(status='FAILURE_RETAINED',error=type(error).__name__+': '+str(error))
    finally:
        os.sched_setaffinity(0,allocation);record['worker_wall_seconds']=time.monotonic()-began
        record['peak_parent_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        write(a.output/'decode-graph-pair.json',record)
    require('torch' not in sys.modules and 'vllm' not in sys.modules,'Parent imported actor framework')
    print(json.dumps({'status':record['status'],'seconds':record['worker_wall_seconds']}));raise SystemExit(0 if record['status']=='BOTH_FRESH_ACTOR_ARMS_RETAINED' else 1)


if __name__=='__main__':main()

"""Tiny archive/admission and exact sampler comparison proof; stdlib only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import e2b_decode_graph_actor_readout_v2_resume_20261008 as reader
import e2b_decode_graph_actor_worker_v2_resume_20261008 as worker
import e2b_batched_sampler_observer_resume_20261008 as observer


def main():
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:raise AssertionError(name)
    def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
    def pin(path):return {'path':str(path),'sha256':reader.sha(path)}
    with tempfile.TemporaryDirectory(prefix='decode-graph-reader-') as temp:
        directory=Path(temp);job=directory/'synthetic_graph_pair';out=job/'worker';out.mkdir(parents=True);(job/'sources').mkdir()
        prep=directory/'preparation.json';actual=directory/'actual.json';manifestpath=directory/'manifest.json'
        packetpin=pin(worker.HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json')
        base={'schema':'e2b_decode_graph_actor_pair_plan_v1','dispatch_admitted':False,'default_off':True,
            'budget':worker.BUDGET,'graph_configuration':worker.GRAPH_CONFIG,'pair_external_seconds':480,
            'original_eight_request_packet':packetpin,
            'actual_eight_request_readout':{'path':'synthetic-retained-failure','sha256':'0'*64},
            'source_sha256':{str(reader.WORKER):reader.sha(reader.WORKER)}}
        save(prep,base);sources={**base['source_sha256'],str(prep):reader.sha(prep)}
        executed={**base,'dispatch_admitted':True,'default_off':False,'source_sha256':sources,'root_source_admission':'synthetic-reviewed'}
        save(actual,executed)
        command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(reader.WORKER),'--plan',str(actual),'--output','{output}','--run']
        manifest={'label':job.name,'kind':'diagnostic','diagnostic_timing':True,'environment':{},'gpus':[0],
            'cpu_threads':3,'worker_threads':2,'max_ram_gib':50,'timeout_seconds':500,'max_gpu_memory_mib':{'0':30720},
            'command':command,'source_sha256':{**sources,str(actual):reader.sha(actual)}}
        save(manifestpath,manifest);(job/'job.json').write_bytes(manifestpath.read_bytes())
        actualcommand=[v.replace('{output}',str(out)) for v in command]
        launch={'job_sha256':reader.sha(manifestpath),'command':actualcommand,'gpus':[0],'uuids':[worker.UUID],
            'environment':{'CUDA_VISIBLE_DEVICES':worker.UUID},'cores':[21,22,23],'boot_id':'synthetic-boot',
            'source_sha256':manifest['source_sha256']}
        receipt={'label':job.name,'command':actualcommand,'gpus':[0],'reason':'completed','exit_code':1,
            'timed_out':False,'wall_seconds':2.,'resource_violation':None}
        save(job/'launch.json',launch);save(job/'receipt.json',receipt);save(out/'executed-pair-plan.json',executed)
        for path,digest in manifest['source_sha256'].items():(job/'sources'/digest).write_bytes(Path(path).read_bytes())
        pair={'schema':'e2b_decode_graph_actor_pair_runtime_v1','plan_sha256':reader.sha(actual),'entry_sha256':reader.sha(reader.WORKER),
            'allocated_cores':[21,22,23],'budget':worker.BUDGET,'pair_external_seconds':480,'worker_wall_seconds':1.,
            'peak_parent_RSS_bytes':1024,'status':'FAILURE_RETAINED','arms':[],
            **{k:False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','automatic_promotion')}}
        save(out/'decode-graph-pair.json',pair)
        plan={'expected_job_label':job.name,'operation':{'job':str(job),'manifest':pin(manifestpath),'admitted_plan':pin(actual),
            'preparation':pin(prep),'root_metadata':{'root_source_admission':'synthetic-reviewed'},'root_sources':{}}}
        admitted=reader.admitted(plan);check('full_synthetic_actual_archive_admission',admitted[1]==executed and admitted[2]==pair)
        result=reader.analyze(plan);check('partial_keeps_no_qualification',result['status']=='PARTIAL_ACTOR_GRAPH_FAILURE_RETAINED' and result['quality_qualified'] is False)
        bad=copy.deepcopy(plan);bad['operation']['root_metadata']['unplanned']=True
        rejects('unexpected_root_metadata',lambda:reader.admitted(bad))
        for name,key,value in [('queue_cost','wall_seconds',501),('timeout','timed_out',True),('resource','resource_violation','RAM'),('status','reason','killed')]:
            old=copy.deepcopy(receipt);receipt[key]=value;save(job/'receipt.json',receipt)
            rejects('receipt_'+name,lambda:reader.admitted(plan));receipt=old;save(job/'receipt.json',receipt)
        old=copy.deepcopy(pair);pair['worker_wall_seconds']=481;save(out/'decode-graph-pair.json',pair)
        rejects('pair_480_budget',lambda:reader.admitted(plan));pair=old;save(out/'decode-graph-pair.json',pair)
        digest=next(iter(manifest['source_sha256'].values()));archive=job/'sources'/digest;content=archive.read_bytes();archive.write_bytes(content+b'changed')
        rejects('actual_archived_bytes_changed',lambda:reader.admitted(plan));archive.write_bytes(content)
        armplan={**executed,'schema':'e2b_decode_graph_actor_plan_v1','graph_arm':'eager','arms':['original']}
        armdir=out/'eager';armdir.mkdir();armpath=out/'eager.plan.json';save(armpath,armplan);save(armdir/'executed-plan.json',armplan)
        code,seams=worker.fork_source();lab=worker.ROOT/'grpo_workstation_lab/orchestration'
        runtime={'schema':'e2b_decode_graph_actor_runtime_v1','graph_arm':'eager','plan_sha256':reader.sha(armpath),
            'entry_sha256':reader.sha(reader.WORKER),'physical_GPU':0,'UUID':worker.UUID,'allocated_cores':[21,22,23],
            'actor_cores':[21,22],'parent_cores':[23],'budget':worker.BUDGET,'worker_wall_seconds':1.,
            'source_fork':{'original_path':str(Path(worker.original.__file__)),'original_sha256':worker.SOURCE_SHA,
                'fork_sha256':hashlib.sha256(code.encode()).hexdigest(),'seams':[[a,b] for a,b in seams],
                'math_and_sampler_sources_unchanged':True,'graph_body_execution_changes_declared':True},
            'inherited_leases':[10,11],'lease_FD_paths':{'10':str(lab/'lease.lock'),'11':str(lab/'gpu-leases'/(worker.UUID+'.lock'))},
            'peak_resources':{'aggregate_RSS_bytes':1024,'GPU0_added_MiB':10},'optimizer_updates':0,
            **{k:False for k in ('sampling_arithmetic_changed','learner_launched','real_episode_or_grader_launched','performance_qualified','whole_cycle_qualified','quality_qualified','automatic_promotion')},
            'stopped_owned_processes':[{'pid':1234}],'actor_PID':1234,'actor_start_identity':{'pid':1234},
            'final_snapshot':{'gpus':{'0':{'owners':[]}}},'actor_argv':worker.actor_command(reader.pin(packetpin),'eager'),
            'status':'FAILURE_RETAINED','error':'synthetic-only'}
        runtimepath=armdir/'decode-graph-actor.json';save(runtimepath,runtime)
        record={'arm':'eager','plan_path':str(armpath),'plan_sha256':reader.sha(armpath),'runtime_path':str(runtimepath),'runtime_sha256':reader.sha(runtimepath),
            'seconds':1.,'exit_code':1,'start_monotonic':1.,'finish_monotonic':2.}
        check('synthetic_failed_arm_source_lease_owner_admitted',reader.arm_runtime(job,executed,pair,record,sources)[1] is None)
        for name,mutate in [('lease',lambda r:r['lease_FD_paths'].update({'10':'wrong'})),('cleanup',lambda r:r['final_snapshot']['gpus']['0']['owners'].append({'pid':1234})),
            ('RAM',lambda r:r['peak_resources'].update(aggregate_RSS_bytes=51*2**30)),('GPU',lambda r:r['peak_resources'].update(GPU0_added_MiB=30001)),
            ('sourcefork',lambda r:r['source_fork'].update(math_and_sampler_sources_unchanged=False)),('actorcores',lambda r:r.update(actor_cores=[21,22,23]))]:
            bad=copy.deepcopy(runtime);mutate(bad);save(runtimepath,bad);bound={**record,'runtime_sha256':reader.sha(runtimepath)}
            rejects('arm_'+name,lambda bound=bound:reader.arm_runtime(job,executed,pair,bound,sources));save(runtimepath,runtime)
    step={'passed':True,'sampling_logprob':-.5,'raw_model_logprob':-.5,'full_vocab_logits_byte_equal':True,
        'requested_and_effective_neutral':True,'vocabulary_size':262144,'density_basis':'e2b_observed_neutral_distribution_v2',
        'raw_FP32_logits_sha256':'0'*64,'actual_TopKTopP_input_sha256':'0'*64,'sampled_token_id':11,
        'actual_penalty_branch':{'called':True,'no_penalties':True,'returned_same_tensor':True,'before_sha256':'1'*64,'after_sha256':'1'*64},
        'action_index':0,'sampler_call_index':0,'commit_observation':{'worker_pid':111,'request_id':'req','row_index':0,
            'source':str(observer.original.RUNNER),'source_sha256':observer.original.RUNNER_SHA,'num_computed_tokens':0,
            'optimistic_seq_len':2,'request_num_tokens':2,'discard':False}}
    state={'row':0,'initial_seed':731731,'state_bytes':8,'state_sha256':'2'*64}
    witness={'steps':[step],'discarded_prefill_steps':[],'committed_observer_sha256':reader.sha(observer.__file__),
        'observer_source_sha256':reader.sha(observer.__file__),'observer_arm':'original','sampling_model_or_reward_arithmetic_changed':False,
        'all_sampled_calls_recorded':1,'worker_pid':111,'internal_engine_request_id':'req','all_passed':True,
        'decode_graph_observation':{'RNG':[{'before':[state],'after':[state]}]}}
    check('original_all_four_rows_and_committed_scoring_unchanged',reader.inherited.assess_witness(witness)['all_original_neutral_fullhash_and_localq_checks_pass'])
    terminal={'finished':True,'choice_index':0,'prompt_token_ids':[1,2],'token_ids':[11],'finish_reason':'stop','stop_reason':None,'model':'same'}
    out=reader.compare([witness,copy.deepcopy(witness)],[terminal,copy.deepcopy(terminal)])
    check('complete_comparison_exact',out['all_sampled_committed_and_discarded_records_exact'] and out['all_generator_state_bytes_exact'] and out['terminal_semantics_exact'])
    for name,mutate in [('q',lambda w:w['steps'][0].update(sampling_logprob=-.4)),('token',lambda w:w['steps'][0].update(sampled_token_id=12)),
        ('rawrow',lambda w:w['steps'][0].update(raw_FP32_logits_sha256='3'*64)),('penaltyrow',lambda w:w['steps'][0]['actual_penalty_branch'].update(before_sha256='4'*64))]:
        bad=copy.deepcopy(witness);mutate(bad);out=reader.compare([witness,bad],[terminal,terminal])
        check('full_actual_'+name+'_difference_retained',out['first_actual_call_divergence'] is not None and out['actual_call_divergence_count']==1)
    bad=copy.deepcopy(witness);bad['decode_graph_observation']['RNG'][0]['before'][0]['state_sha256']='5'*64
    rejects('different_seeded_initial_state',lambda:reader.compare([witness,bad],[terminal,terminal]))
    bad=copy.deepcopy(witness);bad['steps'][0]['full_vocab_logits_byte_equal']=False
    rejects('original_sampler_gate_not_relaxed',lambda:reader.inherited.assess_witness(bad))
    default=subprocess.run([sys.executable,'-B',reader.__file__],capture_output=True,text=True,check=True)
    check('reader_default_off',json.loads(default.stdout)=={'dispatch_admitted':False,'framework_imports':0,'GPU_calls':0,'actual_arm_outputs_read':False})
    check('no_frameworks',not any(n in sys.modules for n in ('torch','vllm','numpy','triton')))
    result={'schema':'e2b_decode_graph_actor_readout_CPU_proof_v2','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(p):reader.sha(p) for p in (Path(reader.__file__).resolve(),Path(__file__).resolve())},
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'affinity':sorted(os.sched_getaffinity(0))},
        'actual_future_arm_outputs_read':False,'framework_imports':0,'GPU_calls':0,
        'scope':'Tiny synthetic exact root/archive/command/resources and failure-arm lease/owner/sourcefork admission, original committed fourrow scorer and complete comparison negatives. Real completed two-arm CUDA/runtime/fit not earned by synthetic proof.'}
    worker.write(worker.HERE/'e2b-decode-graph-actor-readout-resume-20261008-CPU-proof-v2.json',result)
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))

if __name__=='__main__':main()

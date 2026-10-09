"""New observer readout negative/positive contracts with tiny synthetic rows."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import e2b_observer_actor_screen_readout_resume_20261008 as reader
import e2b_batched_sampler_observer_resume_20261008 as observer


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    def rejects(n,fn):
        try:fn()
        except (ValueError,KeyError):check(n,True)
        else:raise AssertionError(n)
    digest=hashlib.sha256(Path(observer.__file__).read_bytes()).hexdigest()
    step={'passed':True,'sampling_logprob':-.5,'raw_model_logprob':-.5,'full_vocab_logits_byte_equal':True,
        'requested_and_effective_neutral':True,'vocabulary_size':262144,'density_basis':'e2b_observed_neutral_distribution_v2',
        'raw_FP32_logits_sha256':'0'*64,'actual_TopKTopP_input_sha256':'0'*64,'sampled_token_id':11,
        'actual_penalty_branch':{'called':True,'no_penalties':True,'returned_same_tensor':True,
            'before_sha256':'1'*64,'after_sha256':'1'*64},'action_index':0,'sampler_call_index':0,
        'commit_observation':{'worker_pid':111,'request_id':'req','row_index':0,
            'source':str(observer.original.RUNNER),'source_sha256':observer.original.RUNNER_SHA,
            'num_computed_tokens':0,'optimistic_seq_len':2,'request_num_tokens':2,'discard':False},
        'observer_host_work':{'callback_wall_seconds':.003,'full_vocab_D2H_rows':4,'full_vocab_D2H_bytes':4*2**20,
            'scalar_D2H_bytes':16,'explicit_stream_waits':1,'immutable_penalty_snapshots':2,
            'hashes_are_independent_full_payloads':True}}
    witness={'steps':[step],'discarded_prefill_steps':[],'committed_observer_sha256':digest,'observer_source_sha256':digest,
        'observer_arm':'batched','sampling_model_or_reward_arithmetic_changed':False,'all_sampled_calls_recorded':1,
        'worker_pid':111,'internal_engine_request_id':'req','all_passed':True}
    out=reader.assess_witness(witness)
    check('all_originalchecks_one_batchedrow_pass',out['all_original_neutral_fullhash_and_localq_checks_pass'] is True
        and out['logical_full_vocab_D2H_bytes']==4*2**20 and out['batched_callback_wall_seconds']==.003)
    for field,value in [('full_vocab_logits_byte_equal',False),('requested_and_effective_neutral',False),
        ('actual_TopKTopP_input_sha256','2'*64),('sampling_logprob',-.4),('passed',False),('vocabulary_size',8)]:
        bad=copy.deepcopy(witness);bad['steps'][0][field]=value
        rejects('row_'+field+'_rejected',lambda bad=bad:reader.assess_witness(bad))
    for field,value in [('before_sha256','2'*64),('no_penalties',False),('returned_same_tensor',False)]:
        bad=copy.deepcopy(witness);bad['steps'][0]['actual_penalty_branch'][field]=value
        rejects('penalty_'+field+'_rejected',lambda bad=bad:reader.assess_witness(bad))
    for field,value in [('full_vocab_D2H_rows',2),('explicit_stream_waits',4),('callback_wall_seconds',float('nan'))]:
        bad=copy.deepcopy(witness);bad['steps'][0]['observer_host_work'][field]=value
        rejects('batch_'+field+'_rejected',lambda bad=bad:reader.assess_witness(bad))
    bad=copy.deepcopy(witness);bad['steps'][0]['commit_observation']['discard']=True
    rejects('discarded_sample_claimed_committed_rejected',lambda:reader.assess_witness(bad))
    bad=copy.deepcopy(witness);bad['all_sampled_calls_recorded']=2
    rejects('missing_actual_sampled_call_rejected',lambda:reader.assess_witness(bad))
    rejects('missing_actual_admission_rejected',lambda:reader.admitted({'operation':None}))
    default=subprocess.run([sys.executable,reader.__file__],capture_output=True,text=True,check=True)
    check('defaultoff_no_actual_payload_or_framework',json.loads(default.stdout)=={'dispatch_admitted':False,
        'framework_imports':0,'GPU_calls':0,'payload_reads':0})
    check('no_framework_imported',not any(n in sys.modules for n in ('torch','vllm','numpy','triton')))
    result={'schema':'e2b_observer_actor_screen_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(reader.__file__),Path(__file__).resolve())},
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'actual_new_results_read':False,'framework_imports':0,'GPU_calls':0,
        'scope':'Tiny originalneutral/fullhash/committed/batchedledger positives+negatives and defaultoff. Full synthetic queue/archive/lifecycle fixture not repeated; root independently reviews exact futurebinding.'}
    with (reader.HERE/'e2b-observer-actor-screen-readout-resume-20261008-CPU-proof-v1.json').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))


if __name__=='__main__':main()

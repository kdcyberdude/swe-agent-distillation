"""Tiny source/interface regression; fake sampler only, no model or framework."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(output):
    began = time.monotonic()
    import e2b_committed_sampler_resume_20261008 as observer
    import e2b_committed_admission_resume_20261008 as admission
    import e2b_offpolicy_parent_committed_resume_20261008 as entry
    checks = []
    def check(name, condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    def rejects(name, function):
        try: function()
        except (ValueError, KeyError, AssertionError): checks.append(name); return
        raise AssertionError('Accepted ' + name)
    code, changes = observer.module_source()
    inverse = code
    for before, after in reversed(changes):
        check('unique_observer_seam_' + str(len(checks)), inverse.count(after) == 1)
        inverse = inverse.replace(after, before)
    check('original_sampler_neutral_math_source_byte_exact_after_inverse', inverse == observer.SOURCE.read_text())
    code, before, after = admission.source()
    check('original_admission_all_gates_byte_exact_after_inverse', code.replace(after, before) == admission.SOURCE.read_text())
    req = NS(req_id='chatcmpl-e2b-' + 'a'*32 + '-1234abcd', num_tokens=6,
             prompt_token_ids=[1,2,3,4,5,6], lora_request=None, sampling_params=NS(seed=42))
    mask = NS(np=[True])
    runner = NS(input_batch=NS(req_ids=[req.req_id], num_reqs=1, num_computed_tokens_cpu=[0]),
                optimistic_seq_lens_cpu=[4], discard_request_mask=mask,
                requests={req.req_id:req}, use_async_scheduling=False)
    check('native_nonfinal_prefill_row_observed', observer.committed_row(runner, req)['discard'] is True)
    mask.np[0] = False
    rejects('mask_length_predicate_mismatch_rejected', lambda: observer.committed_row(runner, req))
    mask.np[0] = True; runner.input_batch.req_ids=['foreign']
    rejects('foreign_request_row_rejected', lambda: observer.committed_row(runner, req))
    runner.input_batch.req_ids=[req.req_id]; runner.optimistic_seq_lens_cpu=[7]
    rejects('optimistic_beyond_native_tokens_rejected', lambda: observer.committed_row(runner, req))
    runner.optimistic_seq_lens_cpu=[4]
    class Logits:
        is_cuda=True; device='fake'; shape=(1,8)
        def detach(self):return self
        def float(self):return self
        def clone(self):return self
    class Matrix:
        shape=(1,1)
        def __init__(self,value):self.value=value
        def __getitem__(self,index):return self.value
    class Sampler:
        logprobs_mode='raw_logprobs'
        def __init__(self):
            self.topk_topp_sampler=NS(forward=lambda *args:None)
            self.apply_penalties=lambda logits,*args:logits
            self.tokens=iter([529,11,12]);self.outputs=[]
        def forward(self,logits,metadata,*args):
            self.apply_penalties(logits,metadata,None)
            self.topk_topp_sampler.forward(logits,None,None,None)
            token=next(self.tokens)
            result=NS(sampled_token_ids=Matrix(token),logprobs_tensors=NS(logprob_token_ids=Matrix(token),logprobs=Matrix(-.5)))
            self.outputs.append(result);return result
    sampler=Sampler();runner.sampler=sampler
    worker=NS(model_runner=runner,device='fake',vllm_config=NS(use_v2_model_runner=False,speculative_config=None))
    original_forward=sampler.forward;original_topk=sampler.topk_topp_sampler.forward;original_penalty=sampler.apply_penalties
    fake_torch=NS()
    sys.modules['torch']=fake_torch
    ns=observer.namespace
    old_sha,old_step=ns['tensor_sha'],ns['observe_step']
    ns['tensor_sha']=lambda tensor:'0'*64
    ns['observe_step']=lambda **kwargs:{'passed':True,'sampled_token_id':kwargs['sampled_id'],'sampling_logprob':kwargs['raw_logprob']}
    try:
        density=ns['DensityWitness']
        external='chatcmpl-e2b-'+'a'*32
        density.e2b_begin_distribution_witness(worker,external,ns['ids_sha'](req.prompt_token_ids),'','/unused',2)
        metadata=NS(no_penalties=True)
        first=sampler.forward(Logits(),metadata)
        check('discarded_sample_return_object_unchanged', first is sampler.outputs[0])
        check('discarded_prefill_separate_no_action', len(worker._e2b_density_arm['steps'])==0 and
              len(worker._e2b_density_arm['discarded_prefill_steps'])==1)
        runner.input_batch.num_computed_tokens_cpu=[4];runner.optimistic_seq_lens_cpu=[6];mask.np[0]=False
        sampler.forward(Logits(),metadata)
        req.num_tokens=7;runner.input_batch.num_computed_tokens_cpu=[6];runner.optimistic_seq_lens_cpu=[7]
        sampler.forward(Logits(),metadata)
        witness=density.e2b_take_distribution_witness(worker,external)
        check('complete_committed_and_dummy_evidence_validated',observer.validate_committed(witness) is None)
        check('all_actual_committed_tokens_keep_full_order', [r['sampled_token_id'] for r in witness['steps']]==[11,12])
        check('dummy_call_does_not_consume_max_steps',len(witness['steps'])==2 and witness['all_sampled_calls_recorded']==3)
        check('committed_action_indices_contiguous', [r['action_index'] for r in witness['steps']]==[0,1])
        check('discarded_action_index_none_full_raw_step_retained',witness['discarded_prefill_steps'][0]['action_index'] is None)
        check('native_sampler_topk_penalty_methods_restored',sampler.forward==original_forward and
              sampler.topk_topp_sampler.forward==original_topk and sampler.apply_penalties==original_penalty)
        for key,value in [('discarded_prefill_steps',[]),('all_sampled_calls_recorded',99),('committed_observer_sha256','f'*64)]:
            bad=copy.deepcopy(witness);bad[key]=value
            rejects('committed_witness_'+key+'_rejected',lambda bad=bad:observer.validate_committed(bad))
        bad=copy.deepcopy(witness);bad['steps'][0]['commit_observation']['discard']=True
        rejects('claimed_committed_discarded_action_rejected',lambda:observer.validate_committed(bad))
    finally:
        ns['tensor_sha'],ns['observe_step']=old_sha,old_step
        sys.modules.pop('torch',None)
    base=json.loads((HERE/'e2b-grpo-session-resume-20261008-packet-v1.json').read_text())
    probe=json.loads(admission.PROBE.read_text())
    old=copy.deepcopy(base['graphics_session'])
    current={**old,'pid':probe['pid'],'start_ticks':probe['start_ticks']}
    packet={**base,'graphics_session':current,'graphics_epoch_rebinding':{
        'root_compute_probe':{'path':str(admission.PROBE),'sha256':admission.PROBE_SHA},'previous_qualified_identity':old}}
    packet['source_sha256']={**base['source_sha256'],str(admission.PROBE):admission.PROBE_SHA}
    old_identity=admission.process_identity
    admission.process_identity=lambda pid:{k:current[k] for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')}
    try:
        proof={'qualified_graphics_session':old}
        check('fresh_exact_root_authorized_graphics_epoch_accepted',admission.graphics_epoch_gate(packet,proof))
        for field,value in [('pid',9999),('start_ticks',1),('UID',1),('argv_sha256','f'*64),('allowed_training_graphics_gpus',[0,2])]:
            bad=copy.deepcopy(packet);bad['graphics_session'][field]=value
            rejects('graphics_'+field+'_mismatch_rejected',lambda bad=bad:admission.graphics_epoch_gate(bad,proof))
        admission.process_identity=lambda pid:{**{k:current[k] for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')},'start_ticks':1}
        rejects('recycled_actual_graphics_epoch_rejected',lambda:admission.graphics_epoch_gate(packet,proof))
    finally:admission.process_identity=old_identity
    observed=copy.deepcopy(base);index=observed['actor_overrides'].index('--worker-extension-cls')+1
    observed['actor_overrides'][index]=entry.OBSERVER
    check('only_observer_class_normalized_for_old_math_qualification',entry.normalize_observer(observed)==base)
    check('actual_actor_invocation_keeps_new_observer',observed['actor_overrides'][index]==entry.OBSERVER)
    bad=copy.deepcopy(observed);bad['actor_overrides'][index]='foreign.Extension'
    rejects('foreign_observer_class_rejected',lambda:entry.normalize_observer(bad))
    runtime=entry.prepared()
    check('learner_new_admission_entry_bound',runtime.main.__globals__['LEARNER']==entry.LEARNER)
    check('parent_collector_self_entry_bound',Path(runtime.main.__globals__['__file__'])==Path(entry.__file__))
    check('session_cpu_callbacks_retained',runtime.Parent.gate.__globals__['_resume_bind_roles'].__name__=='bind_roles')
    check('no_framework_or_GPU_imports',not any(k in sys.modules for k in ('torch','numpy','vllm','transformers')))
    result={'schema':'e2b_committed_sampler_CPU_source_interface_proof_v1','status':'PASS','checks':checks,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'framework_imports':0,'GPU_calls':0,
        'source_sha256':{str(HERE/name):hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
            ['e2b_committed_sampler_resume_20261008.py','e2b_committed_admission_resume_20261008.py',
             'e2b_committed_learner_resume_20261008.py','e2b_offpolicy_parent_committed_resume_20261008.py',Path(__file__).name]},
        'scope':'Source inverse equality and actual observer closure with fake native sampler/mask only. Original numerical/math checks reused, not rerun; old extra-prefix mismatch remains uncertified. No actor/model/container/HTTP work.'}
    with output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'wall_seconds':result['wall_seconds']}))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    main(Path(sys.argv[1]))

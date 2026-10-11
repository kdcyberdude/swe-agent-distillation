"""Passive host metadata only; the native sampler returns its original object."""
import hashlib
import json
import os
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
OLD=HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-provider-v1.py'
OLD_SHA='2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75'

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact earned request-indexed native metadata provider')
    m=ModuleType('_M2_passive_host_metadata');m.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(m));return m

def build_extension(base):
    host=original()
    class PassiveNativeM2Witness(base):
        def e2b_native_m2_head(self):
            # Identical native head/KV descriptor RPC; only provider provenance changes.
            method=host.build_extension(base,None,None).e2b_native_m2_head
            fields=method(self)
            fields['native_M2']['provider_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            fields['native_M2']['observer_mode']='passive_host_metadata'
            return fields

        def e2b_begin_m2_distribution_witness(self,requests):
            require(not any(hasattr(self,name) for name in ('_e2b_m2_arm','_e2b_density_arm','_e2b_passive_m2_arm')),'No overlapping observer')
            require(not self.vllm_config.use_v2_model_runner and not self.vllm_config.speculative_config
                and not self.model_runner.use_async_scheduling and self.vllm_config.model_config.enforce_eager
                and getattr(self.model_runner,'_e2b_expand_binding',None) is None,'Unchanged synchronous native eager cohort')
            require(len(requests)==2 and [r['K6_index'] for r in requests]==[0,1],'Original ordered K6 first ACTING pair')
            states={}
            for request in requests:
                require(request['seed']==731731+request['K6_index'] and request['max_steps']==512
                    and request['external_request_id'] not in states,'Original distinct seed/token contract')
                states[request['external_request_id']]=dict(request,committed_sample_calls=0,discarded_prefill_calls=0)
            sampler=self.model_runner.sampler
            frame=dict(states=states,calls=[],forward=sampler.forward,in_forward=False,failed=False)
            def forward(logits,sampling_metadata,predict_bonus_token=False,logprobs_mode_override=None):
                require(not frame['in_forward'] and not predict_bonus_token,'One non-speculative native forward')
                bound=host.row_bindings(self.model_runner,sampling_metadata,states)
                require(len(frame['calls'])<1088 and all(state['committed_sample_calls']<512
                    and (not row['discard'] or state['discarded_prefill_calls']<32) for state,req,row in bound),
                    'Bounded host-only per-request ledger')
                frame['in_forward']=True
                try:
                    result=frame['forward'](logits,sampling_metadata,predict_bonus_token,logprobs_mode_override)
                    require([row for _,_,row in host.row_bindings(self.model_runner,sampling_metadata,states)]==[row for _,_,row in bound],
                        'Original request/commit mapping unchanged through native sampler')
                    for state,request,row in bound:
                        state['discarded_prefill_calls' if row['discard'] else 'committed_sample_calls']+=1
                    frame['calls'].append(dict(index=len(frame['calls']),rows=[row for _,_,row in bound],
                        native_sampler_called_once=True,generator_identity_follows_request=True))
                    return result
                except BaseException:
                    frame['failed']=True;raise
                finally:frame['in_forward']=False
            sampler.forward=forward;self._e2b_passive_m2_arm=frame
            return dict(armed=True,worker_pid=os.getpid(),request_ids=list(states),max_requests=2,observer_mode='passive_host_metadata')

        def e2b_take_m2_distribution_witness(self,request_ids):
            require(hasattr(self,'_e2b_passive_m2_arm'),'Passive native arm exists')
            frame=self._e2b_passive_m2_arm
            require(request_ids==list(frame['states']) and not frame['in_forward'],'Exact quiescent original pair')
            self.model_runner.sampler.forward=frame['forward'];del self._e2b_passive_m2_arm
            return dict(schema='e2b_original_K6_native_M2_passive_host_witness_v1',worker_pid=os.getpid(),restored=True,
                requests=list(frame['states'].values()),calls=frame['calls'],native_failure=frame['failed'],
                provider_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),host_mapping_source_sha256=OLD_SHA,
                native_runner_sha256=host.RUNNER_SHA,actual_simultaneous_committed_decode=any(len(c['rows'])==2
                    and all(r['decode'] and not r['discard'] for r in c['rows']) for c in frame['calls']),
                native_sampler_arithmetic_changed=False,B1_fusion_installed=False,full_vocabulary_D2H_bytes=0,
                extra_tensor_item_bool_equal_hash_logsoftmax_calls=0,extra_generator_get_state_offset_calls=0,
                native_token_async_copy_commit_and_discard_rewind='Unchanged original gpu_model_runner; wrapper never accesses output tensors or generator state',
                selected_token_and_raw_q='Original native API outputs after request completion; no diagnostic re-evaluation in timed sampler',
                numerical_qualified=False,whole_cycle=False,quality_qualified=False,performance_qualified=False)
    return PassiveNativeM2Witness

def runtime_extension():
    require(os.environ.get('E2B_NATIVE_M2_ADMITTED')=='1','Default-off root-owned actor opt-in')
    host=original();require(hashlib.sha256(host.RUNNER.read_bytes()).hexdigest()==host.RUNNER_SHA,'Exact native async commit/discard source')
    from e2b_cycle_runtime_witness_v1 import CycleWitness
    return build_extension(CycleWitness)

if __name__=='__main__':print(json.dumps(dict(default_off=True,framework_imports=0)))

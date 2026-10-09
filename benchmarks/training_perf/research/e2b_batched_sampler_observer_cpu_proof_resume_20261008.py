"""Bounded exact observer batching/callback proof with stdlib fake transfers."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time
from types import SimpleNamespace as NS
import e2b_batched_sampler_observer_resume_20261008 as observer


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});checks=[];pending=[];events=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    def rejects(n,f):
        try:f()
        except (ValueError,AssertionError):check(n,True)
        else:raise AssertionError(n)
    for arm in observer.ARMS:
        source,seams=observer.source_for(arm)
        for before,after in reversed(seams):
            check(arm+'_unique_seam_'+str(len(checks)),source.count(after)==1);source=source.replace(after,before)
        check(arm+'_source_inverse_exact',source==observer.original.module_source()[0])
    class Tensor:
        dtype='F32';device='fake';is_cuda=True
        def __init__(self,raw,shape=(1,262144),host=False):self.raw=bytes(raw);self.shape=shape;self.host=host
        def is_contiguous(self):return True
        def view(self,dtype):return self
        def numpy(self):
            check('no_host_read_before_wait_'+str(len(checks)),not pending);return self.raw
        def copy_(self,tensor,non_blocking):
            check('copy_nonblocking_'+str(len(checks)),non_blocking is True)
            pending.append(lambda:setattr(self,'raw',bytes(tensor.raw)));events.append('copy');return self
        def detach(self):return self
        def clone(self):events.append('clone');return Tensor(self.raw,self.shape)
        def float(self):return self
    class Buffer:
        def __init__(self,shape):
            self.shape=shape;self.rows=[Tensor(b'',shape[1:],True) for _ in range(shape[0])]
        def __getitem__(self,index):return self.rows[index]
        def copy_(self,tensor,non_blocking):
            check('scalar_copy_nonblocking',non_blocking is True)
            pending.append(lambda:[setattr(t,'raw',struct.pack('<f',v)) for t,v in zip(self.rows,tensor.values)])
            events.append('scalar_copy');return self
    def empty(shape,dtype,device,pin_memory):
        check('pinned_CPU_buffer_'+str(len(checks)),dtype=='F32' and device=='cpu' and pin_memory is True)
        return Buffer(shape)
    def synchronize():
        events.append('wait')
        for callback in pending:callback()
        pending.clear()
    torch=NS(float32='F32',uint8='U8',empty=empty,stack=lambda scalars:NS(values=[struct.unpack('<f',t.raw)[0] for t in scalars]),
        cuda=NS(current_stream=lambda device:NS(synchronize=synchronize)))
    sys.modules['torch']=torch
    try:
        raws=[struct.pack('<f',value)*262144 for value in (1.,1.,2.,3.)]
        state={'raw':Tensor(raws[0]),'topk':{'logits':Tensor(raws[1])},
            'penalty':{'before_sha256':Tensor(raws[2]),'after_sha256':Tensor(raws[3])}}
        names=('temperature','presence_penalties','frequency_penalties','repetition_penalties')
        metadata=NS(**{n:Tensor(struct.pack('<f',v),(1,)) for n,v in zip(names,(1.,-0.,.25,1.))},no_penalties=True)
        hashes,proxy,receipt=observer.prepare_step(state,metadata)
        check('all_four_independent_hashes_equal_direct_byte_reference',hashes=={n:hashlib.sha256(raw).hexdigest()
            for n,raw in zip(('raw','topk','penalty_before','penalty_after'),raws)})
        check('all_copies_before_one_wait',events==['copy']*4+['scalar_copy','wait'])
        check('distinct_before_after_not_silently_reused',hashes['penalty_before']!=hashes['penalty_after'])
        check('actual_penalty_public_hash_fields_restored',state['penalty']==
            {'before_sha256':hashes['penalty_before'],'after_sha256':hashes['penalty_after']})
        check('scalar_raw_signedzero_bits_preserved',proxy.presence_penalties.raw==struct.pack('<f',-0.))
        check('metadata_nonscalar_flags_actual_delegated',proxy.no_penalties is True)
        check('logical_full_copy_ledger_unchanged_four_MiB',receipt['full_vocab_D2H_bytes']==4*2**20
            and receipt['scalar_D2H_bytes']==16 and receipt['explicit_stream_waits']==1)
        rows_id=id(state['observer_host_rows']);scalar_id=id(state['observer_host_scalars'])
        state['penalty']={'before_sha256':Tensor(raws[2]),'after_sha256':Tensor(raws[3])};events.clear()
        observer.prepare_step(state,metadata)
        check('request_buffers_reused_only_after_wait',id(state['observer_host_rows'])==rows_id
            and id(state['observer_host_scalars'])==scalar_id and events==['copy']*4+['scalar_copy','wait'])
        bad={'raw':Tensor(b'',(1,8)),'topk':{'logits':Tensor(b'',(1,8))},
            'penalty':{'before_sha256':Tensor(b'',(1,8)),'after_sha256':Tensor(b'',(1,8))}}
        rejects('wrong_vocabulary_rejected',lambda:observer.prepare_step(bad,metadata))
        # Run the actual changed nested sampler/penalty/topk callbacks. Numerical
        # observe_step is mocked here; its original body/source is inverse-bound above.
        class Matrix:
            shape=(1,1)
            def __init__(self,value):self.value=value
            def __getitem__(self,index):return self.value
        for arm in observer.ARMS:
            ns=observer.NAMESPACES[arm];oldstep,oldsha,oldprep=ns['observe_step'],ns['tensor_sha'],ns['_prepare_step']
            callbacks=[];savedraw=[]
            def step(**kwargs):
                callbacks.append('observe');return {'passed':True,'sampled_token_id':kwargs['sampled_id'],
                    'sampling_logprob':kwargs['raw_logprob']}
            def prep(state,metadata):
                callbacks.append('batch_after_sampler')
                check('before_after_immutable_distinct_'+arm,state['penalty']['before_sha256'] is not state['penalty']['after_sha256'])
                return {'raw':'0'*64,'topk':'0'*64},metadata,{'test_only':True}
            ns['observe_step']=step;ns['tensor_sha']=lambda _:('0'*64);ns['_prepare_step']=prep
            req=NS(req_id='chatcmpl-e2b-'+'a'*32+'-1234abcd',num_tokens=2,prompt_token_ids=[1,2],lora_request=None,sampling_params=NS(seed=42))
            sampler=NS(logprobs_mode='raw_logprobs',topk_topp_sampler=NS(forward=lambda *args:callbacks.append('original_topk')))
            def penalty(logits,*args):callbacks.append('original_penalty');return logits
            def forward(logits,metadata,*args):
                sampler.apply_penalties(logits,metadata,None);sampler.topk_topp_sampler.forward(logits,None,None,None)
                callbacks.append('original_sampler_return');return NS(sampled_token_ids=Matrix(11),
                    logprobs_tensors=NS(logprob_token_ids=Matrix(11),logprobs=Matrix(-.5)))
            sampler.forward=forward;sampler.apply_penalties=penalty
            runner=NS(input_batch=NS(req_ids=[req.req_id],num_reqs=1,num_computed_tokens_cpu=[0]),
                optimistic_seq_lens_cpu=[2],discard_request_mask=NS(np=[False]),requests={req.req_id:req},
                use_async_scheduling=False,sampler=sampler)
            instance=NS(model_runner=runner,device='fake',vllm_config=NS(use_v2_model_runner=False,speculative_config=None))
            originals=(sampler.forward,sampler.apply_penalties,sampler.topk_topp_sampler.forward)
            try:
                ns['DensityWitness'].e2b_begin_distribution_witness(instance,'chatcmpl-e2b-'+'a'*32,ns['ids_sha']([1,2]),'','/unused',512)
                original_logits=Tensor(b'test');returned=sampler.forward(original_logits,NS(no_penalties=True))
                check(arm+'_original_callback_order',callbacks==['original_penalty','original_topk','original_sampler_return']
                    +(['batch_after_sampler'] if arm=='batched' else [])+['observe'])
                check(arm+'_original_return_and_input_unmodified',returned.sampled_token_ids.value==11 and original_logits.raw==b'test')
                witness=ns['DensityWitness'].e2b_take_distribution_witness(instance,'chatcmpl-e2b-'+'a'*32)
                check(arm+'_methods_restored',originals==(sampler.forward,sampler.apply_penalties,sampler.topk_topp_sampler.forward))
                check(arm+'_committed_call_identity_retained',witness['steps'][0]['action_index']==0
                    and witness['steps'][0]['commit_observation']['discard'] is False)
            finally:ns['observe_step'],ns['tensor_sha'],ns['_prepare_step']=oldstep,oldsha,oldprep
    finally:sys.modules.pop('torch',None)
    first=observer.cached_legacy();check('pure_helper_cached_same_module',observer.cached_legacy() is first)
    check('cached_capture_helper_no_mutated_state',set(vars(first))==set(vars(observer.cached_legacy())))
    check('no_real_framework_imports',not any(n in sys.modules for n in ('torch','numpy','vllm','triton')))
    result={'schema':'e2b_batched_sampler_observer_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(observer.__file__),Path(__file__).resolve())},
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'GPU_calls':0,'HTTP_calls':0,'framework_imports':0,
        'actual_new_sampler_results_read':False,'sampling_arithmetic_changed':False,
        'scope':'Actual new callback ordering and source inverses; stdlib queued-transfer simulation/direct full-row hashes and signedzero metadata. CUDA pinned/nonblocking behavior remains a prospective GPU diagnostic.'}
    path=Path(__file__).parent/'e2b-batched-sampler-observer-resume-20261008-CPU-proof-v1.json'
    with path.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))


if __name__=='__main__':main()

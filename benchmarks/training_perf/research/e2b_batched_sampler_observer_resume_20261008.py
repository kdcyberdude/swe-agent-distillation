"""Observer-only batching: unchanged native sampling and four exact row hashes."""
import hashlib
import math
from pathlib import Path
import time
import e2b_reboot_committed_sampler_resume_20261008 as original
from e2b_chat_sampler_witness_v1 import legacy as load_legacy
from e2b_public_episode_v1 import require

HERE=Path(__file__).resolve().parent
ORIGINAL_SHA='1bd67167d6746ddade39d4dd1c00a02cecfaec049dea6894ca92d7c90772ab74'
ARMS=('original','cached_legacy','batched')
_LEGACY=None


def cached_legacy():
    global _LEGACY
    if _LEGACY is None:_LEGACY=load_legacy()
    return _LEGACY


class HostMetadata:
    def __init__(self,original_metadata,fields):self.original,self.fields=original_metadata,fields
    def __getattr__(self,name):
        return self.fields[name] if name in self.fields else getattr(self.original,name)


def prepare_step(state,metadata):
    """Five asynchronous copies, one current-stream wait, independent exact hashes."""
    import torch
    began=time.perf_counter()
    snapshots=[state['raw'],state['topk']['logits'],state['penalty']['before_sha256'],state['penalty']['after_sha256']]
    shape=state['raw'].shape;device=state['raw'].device
    require(len(shape)==2 and shape[0]==1 and shape[1]==262144
        and all(t.dtype==torch.float32 and t.shape==shape and t.device==device and t.is_cuda
            and t.is_contiguous() for t in snapshots),'Exact immutable FP32 E2B vocabulary snapshots required')
    names=('temperature','presence_penalties','frequency_penalties','repetition_penalties')
    scalars=[getattr(metadata,n) for n in names]
    require(all(t.dtype==torch.float32 and t.device==device and t.is_cuda and tuple(t.shape)==(1,)
        for t in scalars),'Actual FP32 one-row sampler scalars required')
    if state.get('observer_host_rows') is None:
        state['observer_host_rows']=torch.empty((4,*shape),dtype=torch.float32,device='cpu',pin_memory=True)
        state['observer_host_scalars']=torch.empty((4,1),dtype=torch.float32,device='cpu',pin_memory=True)
    rows,scalar_host=state['observer_host_rows'],state['observer_host_scalars']
    for index,tensor in enumerate(snapshots):rows[index].copy_(tensor,non_blocking=True)
    scalar_host.copy_(torch.stack(scalars),non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    hashes={name:hashlib.sha256(memoryview(rows[i].view(torch.uint8).numpy())).hexdigest()
        for i,name in enumerate(('raw','topk','penalty_before','penalty_after'))}
    state['penalty']['before_sha256']=hashes['penalty_before'];state['penalty']['after_sha256']=hashes['penalty_after']
    proxy=HostMetadata(metadata,{name:scalar_host[i] for i,name in enumerate(names)})
    return hashes,proxy,{'callback_wall_seconds':time.perf_counter()-began,'full_vocab_D2H_rows':4,
        'full_vocab_D2H_bytes':4*262144*4,'scalar_D2H_bytes':16,'explicit_stream_waits':1,
        'immutable_penalty_snapshots':2,'hashes_are_independent_full_payloads':True,
        'timing_includes_waits_and_hashing_not_exclusive_CPU_cost':True}


def source_for(arm):
    require(arm in ARMS,'Unknown observer arm')
    require(hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()==ORIGINAL_SHA,
        'Frozen original committed observer changed')
    code,_=original.module_source();seams=[]
    if arm!='original':
        before='    capture=legacy();original=None;error=None'
        after='    capture=_cached_legacy();original=None;error=None'
        require(code.count(before)==1,'Pure legacy cache seam changed');code=code.replace(before,after);seams.append((before,after))
    if arm=='batched':
        changes=[
            ('penalty_branch):\n','penalty_branch,snapshot_hashes):\n'),
            ('before=tensor_sha(logits)','before=logits.detach().clone()'),
            ("'after_sha256':tensor_sha(result)","'after_sha256':result.detach().clone()"),
            ("'raw_FP32_logits_sha256':tensor_sha(raw_logits),'actual_TopKTopP_input_sha256':tensor_sha(topk_input)",
             "'raw_FP32_logits_sha256':snapshot_hashes['raw'],'actual_TopKTopP_input_sha256':snapshot_hashes['topk']"),
            ('            step=observe_step(params=req.sampling_params,metadata=sampling_metadata,raw_logits=state[\'raw\'],',
             "            snapshot_hashes, observed_metadata, host_work = _prepare_step(state,sampling_metadata)\n"
             "            step=observe_step(params=req.sampling_params,metadata=observed_metadata,raw_logits=state['raw'],"),
            ("penalty_branch=state['penalty'])", "penalty_branch=state['penalty'],snapshot_hashes=snapshot_hashes)\n"
             "            step['observer_host_work'] = host_work"),
        ]
        for before,after in changes:
            require(code.count(before)==1,'Unique batching seam changed: '+before)
            code=code.replace(before,after);seams.append((before,after))
    return code,seams


def namespace_for(arm):
    code,_=source_for(arm)
    namespace={'__name__':'_e2b_'+arm+'_observer','__file__':str(original.SOURCE),
        '_committed_row':original.committed_row,'_observer_sha256':lambda:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        '_cached_legacy':cached_legacy,'_prepare_step':prepare_step}
    exec(compile(code,str(original.SOURCE)+':'+arm+'-observer-only','exec'),namespace)
    return namespace


NAMESPACES={arm:namespace_for(arm) for arm in ARMS}


class ObserverScreenWitness(original.CommittedCycleWitness):
    def e2b_begin_distribution_witness(self,request_id,prompt_sha256,lora_alias,lora_directory,max_steps,observer_arm):
        require(observer_arm in ARMS and not hasattr(self,'_observer_screen_arm'),'Quiet admitted observer arm required')
        require(hashlib.sha256(original.RUNNER.read_bytes()).hexdigest()==original.RUNNER_SHA,'Native runner changed')
        # Cache a source-verified, pure module only; native sampler and metadata stay original.
        if observer_arm!='original':cached_legacy()
        self._observer_screen_arm=observer_arm
        try:
            result=NAMESPACES[observer_arm]['DensityWitness'].e2b_begin_distribution_witness(
                self,request_id,prompt_sha256,lora_alias,lora_directory,max_steps)
        except BaseException:
            del self._observer_screen_arm;raise
        return {**result,'observer_arm':observer_arm,'observer_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def e2b_take_distribution_witness(self,request_id):
        require(hasattr(self,'_observer_screen_arm'),'No observer screen armed')
        arm=self._observer_screen_arm
        result=NAMESPACES[arm]['DensityWitness'].e2b_take_distribution_witness(self,request_id)
        del self._observer_screen_arm
        return {**result,'observer_arm':arm,'observer_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'sampling_model_or_reward_arithmetic_changed':False,'original_committed_source_sha256':ORIGINAL_SHA}


def validate_committed(witness):
    require(witness['committed_observer_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        and witness['observer_source_sha256']==witness['committed_observer_sha256']
        and witness['observer_arm'] in ARMS and witness['sampling_model_or_reward_arithmetic_changed'] is False,
        'Actual new observer source/arm differs')
    # Exact original predicate/index/density checks with this declared source identity.
    raw=Path(original.__file__).read_text()
    start=raw.index('def validate_committed(');end=raw.index('\n\ndef module_source(',start)
    namespace={**vars(original),'__file__':__file__};exec(compile(raw[start:end],__file__+':original-validator','exec'),namespace)
    return namespace['validate_committed'](witness)

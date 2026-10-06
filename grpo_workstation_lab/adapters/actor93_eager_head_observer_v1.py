"""Opt-in pass-through observation of actual last-PP hidden/head rows."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
from types import MethodType

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/'grpo_workstation_lab'


def require(value,message):
    if not value:raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def private_json(path):
    path=Path(path)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as stream:
        info=os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid(),'Private observer JSON owner/type differs')
        return json.load(stream)


def armed(config,config_sha):
    path=Path(config['arming_path'])
    if not path.exists():return None
    arm=private_json(path)
    require(arm.get('root_authorized_once') is True and arm.get('observer_config_sha256')==config_sha,
            'Original root observer arming association differs')
    link=arm['parent_owned']
    require(sha(link['path'])==link['sha256'],'Original observer parent owner changed')
    owner=private_json(link['path'])
    cgroups=[line.split(':',2)[-1] for line in Path('/proc/self/cgroup').read_text().splitlines()]
    require(owner['unit']==config['unit'] and owner['control_group'] in cgroups
        and config['unit'] in Path(owner['control_group']).parts
        and owner['invocation_id']==os.environ.get('INVOCATION_ID')
        and arm['invocation_id']==owner['invocation_id'], 'Original observer service/process scope differs')
    main=Path('/proc')/str(owner['main_pid'])
    require(int((main/'stat').read_text().rsplit(')',1)[1].split()[19])==owner['main_start_ticks']
        and owner['control_group'] in [line.split(':',2)[-1] for line in (main/'cgroup').read_text().splitlines()],
        'Original observer main process identity differs')
    return arm


def rank_identity(config,torch):
    from vllm.distributed.parallel_state import get_pp_group
    rank=get_pp_group().rank_in_group
    require(rank==2,'Actual last PP2 observer required')
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    value=str(getattr(props,'uuid',''))
    if not value.startswith('GPU-'):value='GPU-'+value
    require(value==config['gpu_uuids'][rank],'Actor observer GPU UUID differs')
    return {'pp_rank':rank,'cuda_device':torch.cuda.current_device(),'uuid':value}


def write_capture(config,label,hidden,record,torch):
    output=Path(config['output_directory'])
    tensor_path=output/f'{label}_hidden.pt'
    with tensor_path.open('xb') as stream:
        torch.save({'kind':'actual_actor_final_hidden_row_v1','hidden_row':hidden,
                    'native_request_id':record['native_request_id'],'query_position':record['query_position'],
                    'target_token_id':record['target_token_id']},stream)
    record={**record,'hidden_row_path':str(tensor_path),'hidden_row_sha256':sha(tensor_path)}
    path=output/f'{label}_head.json'
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(record,stream,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def wrap_sample(original,config,config_sha,torch):
    seen=set();bound_native={}
    def observed(runner,hidden_states,input_batch,grammar_output):
        arm=armed(config,config_sha)
        if arm is None or not runner.is_last_pp_rank or len(input_batch.req_ids)!=1:
            return original(runner,hidden_states,input_batch,grammar_output)
        native=input_batch.req_ids[0]
        witness=getattr(runner,'_grpo_v2_requests',{}).get(native)
        if witness is None:
            return original(runner,hidden_states,input_batch,grammar_output)
        slot=int(input_batch.idx_mapping_np[0])
        length=int(runner.req_states.total_len.gpu[slot].item())
        targets=[t for t in config['targets'] if t['label'] not in seen
                 and t['prefix_tokens']==length and t['request_prompt_sha256']==witness['prompt_sha256']]
        if not targets:return original(runner,hidden_states,input_batch,grammar_output)
        require(len(targets)==1 and grammar_output is None and runner.batch_sharder is None
            and runner.speculator is None and input_batch.num_draft_tokens==0,
            'One ordinary neutral unsharded actor sample required')
        states=runner.sampler.sampling_states
        require(runner.sampler.logprobs_mode=='raw_logprobs' and runner.sampler.trace_replay_state is None
            and float(states.temperature.np[slot])==1.0 and float(states.top_p.np[slot])==1.0
            and int(states.top_k.np[slot])==states.vocab_size and float(states.min_p.np[slot])==0.0
            and not bool(runner.sampler.needs_logits_processing[slot])
            and not bool(runner.sampler.penalties_state.use_penalty[slot]), 'Actual neutral sampler controls differ')
        target=targets[0]
        prefix=runner.req_states.all_token_ids.gpu[slot,:length].tolist()
        require(witness['prompt_token_count']==target['request_prompt_tokens'],
                'Actual eager actor prompt length differs from frozen request')
        require(bound_native.get(witness['prompt_sha256']) in (None,native),
                'Observer prompt targets belong to another native request')
        states=hidden_states[input_batch.logits_indices]
        require(states.shape==(1,5376) and states.dtype==torch.bfloat16,'Actual actor selected BF16hidden shape differs')
        model=runner.model
        language=getattr(model,'language_model',model)
        processor=language.logits_processor
        compute=model.compute_logits;get_logits=processor._get_logits
        prior_compute=model.__dict__.get('compute_logits');had_compute='compute_logits' in model.__dict__
        prior_get=processor.__dict__.get('_get_logits');had_get='_get_logits' in processor.__dict__
        pre=[];post=[];inputs=[]
        def raw(*args,**kwargs):
            output=get_logits(*args,**kwargs)
            require(output is not None and output.shape==(1,config['vocab_size']), 'Actual precap logits shape differs')
            pre.append(output.detach().clone())
            return output
        def head(_model,values):
            require(values.shape==states.shape and torch.equal(values,states),'Actual head input differs from selected actor row')
            inputs.append(values.detach().to('cpu',copy=True))
            output=compute(values)
            require(output is not None and output.shape==(1,config['vocab_size']),'Actual postcap logits shape differs')
            post.append(output.detach().clone())
            return output
        processor._get_logits=raw
        model.compute_logits=MethodType(head,model)
        try:
            result=original(runner,hidden_states,input_batch,grammar_output)
        finally:
            if had_compute:model.compute_logits=prior_compute
            else:del model.compute_logits
            if had_get:processor._get_logits=prior_get
            else:del processor._get_logits
        require(len(pre)==len(post)==len(inputs)==1,'Delegate must observe actual head exactly once')
        sampler=result[0]
        require(int(result[1][0].item())==1 and sampler.logprobs_tensors is not None,
                'Only actual committed one-token sample is captured')
        token=int(sampler.sampled_token_ids[0,0].item())
        selected=int(sampler.logprobs_tensors.logprob_token_ids[0,0].item())
        score=float(sampler.logprobs_tensors.logprobs[0,0].item())
        require(token==selected,'Actual sampled token/rawscore row differs')
        post32=post[0][0].float();target_id=target['target_token_id']
        lse=float(torch.logsumexp(post32,dim=-1).item())
        density=float(torch.log_softmax(post32,dim=-1)[target_id].item())
        sampled_density=float(torch.log_softmax(post32,dim=-1)[token].item())
        require(abs(sampled_density-score)<=2e-5 and torch.isfinite(pre[0][0,target_id])
            and torch.isfinite(post32[target_id]),'Actual neutral sampler density/head output differs')
        record={'kind':'actual_actor_hidden_head_row_capture_v1','status':'actual_committed_actor_sample_captured',
            'observer_config_sha256':config_sha,'arming':arm,'label':target['label'],
            'native_request_id':native,'prefix_ids_sha256':ids_sha(prefix),'prefix_tokens':length,
            'actual_prefix_ids':prefix,'historical_prefix_ids_sha256':target['prefix_ids_sha256'],
            'historical_prefix_equal':ids_sha(prefix)==target['prefix_ids_sha256'],
            'fresh_actor_arithmetic':'eager_no_prefix_custom_ops_none_precision_casts_configured_true',
            'request_prompt_sha256':witness['prompt_sha256'],'request_prompt_tokens':witness['prompt_token_count'],
            'query_position':length-1,'target_token_id':target_id,'reference':target['reference'],
            'pre_softcap_target_logit':float(pre[0][0,target_id].float().item()),
            'post_softcap_target_logit':float(post32[target_id].item()),'FP32_logsumexp':lse,
            'target_raw_logprob':density,'sampled_token_id':token,'sampled_raw_logprob':score,
            'head_independent_sampled_logprob':sampled_density,'actual_head_input_dtype':str(states.dtype),
            'actual_head_precap_dtype':str(pre[0].dtype),'actual_head_postcap_dtype':str(post[0].dtype),
            'worker_pid':os.getpid(),'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
            'invocation_id':os.environ.get('INVOCATION_ID'),**rank_identity(config,torch),
            'full_resident_weight_equivalence_verified':False,'optimizer_admission':False,
            'scope':'Fresh eager actor actual selected finalhiddenrow/headoutputs and true inputIDs; unchanged compute/sample delegatedonce. Historical target token is observed, not forced; historical prefix equality is a flag, never assumed. New actor/learner qualification required.'}
        write_capture(config,target['label'],inputs[0],record,torch)
        seen.add(target['label']);bound_native[witness['prompt_sha256']]=native
        return result
    return observed


def install(config_path):
    config_path=Path(config_path).resolve()
    expected=os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256']
    require(sha(config_path)==expected,'Root observer config bytes differ')
    config=private_json(config_path)
    require(config.get('kind')=='actual_actor_hidden_head_row_observer_config_v1'
        and config.get('optimizer_admission') is False and config.get('vocab_size')==262144
        and len(config.get('targets',[]))==3
        and config_path.parent==Path(config['output_directory'])
        and Path(config['arming_path']).parent==config_path.parent and LAB/'experiments' in config_path.parents,
        'Exact bounded root actor observer configuration required')
    info=config_path.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid==os.getuid() and stat.S_IMODE(info.st_mode)==0o700,
            'Private actor observer directory required')
    for relative,value in config['source_sha256'].items():require(sha(ROOT/relative)==value,'Observer source changed: '+relative)
    require(config['source_sha256'].get(str(Path(__file__).resolve().relative_to(ROOT)))==sha(__file__), 'Observer ownsource pin required')
    for target in config['targets']:
        require(target['query_position']==target['prefix_tokens']-1 and 0<=target['target_token_id']<262144
            and 0<target['request_prompt_tokens']<=target['prefix_tokens']<=32768
            and target['label'].replace('_','').isalnum(),'Exact bounded target prefix required')
    require(len({t['label'] for t in config['targets']})==len(config['targets'])
        and len({t['prefix_tokens'] for t in config['targets']})==len(config['targets']), 'Duplicate observer targets')
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    source=Path(inspect.getsourcefile(GPUModelRunner))
    require(config['source_sha256'].get(str(source.relative_to(ROOT)))==sha(source), 'Actual staged runner source pin required')
    require(not getattr(GPUModelRunner,'_grpo_actual_head_row_observer_installed',False), 'Actor observer already installed')
    GPUModelRunner.sample=wrap_sample(GPUModelRunner.sample,config,expected,torch)
    GPUModelRunner._grpo_actual_head_row_observer_installed=True

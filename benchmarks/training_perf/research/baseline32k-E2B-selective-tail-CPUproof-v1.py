"""CPU index/mask and mock dependency proof; not actual Gemma numerics."""
import hashlib,importlib.util,json,os,resource,signal,time,types
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;B=H.parents[1]/'results/training_perf'
OUT=H/'baseline32k-E2B-selective-tail-CPUproof-v1.json'
def pin(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
    preliminary=json.loads(OUT.read_text()) if OUT.exists() else None
    assert os.sched_getaffinity(0)=={44};resource.setrlimit(resource.RLIMIT_AS,(1024*2**20,1024*2**20));signal.alarm(60);began=time.monotonic()
    candidate=H/'baseline32k-E2B-selective-tail-candidate-v1.py';spec=importlib.util.spec_from_file_location('_private_selective_source',candidate);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    source=B/'unsloth-large-package-source-v1/transformers/models/gemma4/modeling_gemma4.py'
    changed,compile_proof=m.prepare_private_textmodel_source(source.read_text())
    grpo_source=B/'unsloth103-trainer-resume-source-v1/UnslothGRPOTrainer.py'
    grpo_changed,grpo_compile_proof=m.prepare_private_GRPO_source(grpo_source.read_text())
    wrong_source_rejections=[]
    for name,prepare,text in [('model',m.prepare_private_textmodel_source,source.read_text()),('GRPO',m.prepare_private_GRPO_source,grpo_source.read_text())]:
        try:prepare(text+'\n# wrong source')
        except AssertionError:wrong_source_rejections.append(name)
        else:raise AssertionError('Wrong source admitted')
    cfg=types.SimpleNamespace(num_hidden_layers=35,num_kv_shared_layers=20,enable_moe_block=False,output_hidden_states=False,output_attentions=False)
    S=9;Q=4;start=S-Q;contract=dict(schema=1,consumer='ordinary_text_grpo_accumulated_loss',returned_rows=Q,full_rows=S,return_hidden_states=True)
    assert m.validate_selection(contract,cfg,False,{}) is contract
    rng=np.random.default_rng(20261012);hidden=rng.normal(size=(1,S,4));PLE=rng.normal(size=(1,S,35,256));ids=np.arange(S)[None,:]
    positions={kind:(rng.normal(size=(1,S,3)),rng.normal(size=(1,S,3))) for kind in ('full_attention','sliding_attention')}
    causal=np.arange(S)[None,:]<=np.arange(S)[:,None];local=causal & (np.arange(S)[None,:]>np.arange(S)[:,None]-3)
    masks=dict(full_attention=causal[None,None],sliding_attention=local[None,None]);inputs=(hidden,PLE,positions,masks,ids)
    unchanged=m.selected_tail_transition(*inputs,None);assert all(a is b for a,b in zip(inputs,unchanged))
    result=m.selected_tail_transition(*inputs,contract)
    for a,b in zip(result[:2],inputs[:2]):assert np.shares_memory(a,b) and a.shape[1]==Q
    assert np.array_equal(result[-1],ids[:,start:])
    assert all(np.array_equal(result[3][kind],mask[...,start:,:]) for kind,mask in masks.items())
    assert result[3]['full_attention'][0,0,0].sum()==6 and not result[3]['full_attention'][0,0,0,6]
    negatives=[]
    for label,config,named,selection,cache in [
        ('large_shared0',types.SimpleNamespace(num_hidden_layers=60,num_kv_shared_layers=0,enable_moe_block=False),{},contract,False),
        ('unknown_consumer',cfg,{},dict(contract,consumer='full_hidden_API'),False),('hidden_stack',cfg,{'output_hidden_states':True},contract,False),
        ('packing',cfg,{'prefix_seg_info':object()},contract,False),('generation_cache',cfg,{},contract,True)]:
        try:m.validate_selection(selection,config,cache,named)
        except AssertionError:negatives.append(label)
        else:raise AssertionError(label+' was admitted')
    try:m.selected_tail_transition(hidden,PLE,positions,dict(masks,full_attention=None),ids,contract)
    except AssertionError:negatives.append('None_mask_offset_provider_missing')
    else:raise AssertionError('None mask incorrectly became left-aligned causal')
    captured=[];returned=types.SimpleNamespace(logits=object())
    def call(**kw):captured.append(kw);return returned
    model=type('PrivateModel',(),{'__call__':lambda self,**kw:call(**kw)})()
    model.config=types.SimpleNamespace(get_text_config=lambda:cfg)
    assert m.private_scoring_call(model,ids,np.ones_like(ids),3) is returned.logits
    assert captured[0][m.PRIVATE_KEY]==contract and captured[0]['use_cache'] is False
    # Tiny two-producer/two-consumer graph with fixed full K/V. It validates
    # dependency and gradient reachability, not Gemma4's real RMS/MLP kernels.
    X=rng.normal(size=(S,4))*.15;Wp=rng.normal(size=(4,4))*.2;Wk=rng.normal(size=(4,3))*.2;Wv=rng.normal(size=(4,4))*.2
    Wq=[rng.normal(size=(4,3))*.2 for _ in range(2)];Wo=[rng.normal(size=(4,4))*.2 for _ in range(2)];incoming=rng.normal(size=(Q-1,4))
    def forward(X,Wk,Wv,selected,wrong_mask=False,trim_KV=False):
        prefix=np.tanh(X@Wp);K=prefix@Wk;V=prefix@Wv;rows=np.arange(start,S) if selected else np.arange(S)
        state=prefix[rows].copy();actual_masks=[causal[rows],local[rows]]
        if wrong_mask:actual_masks=[causal[:len(rows)],local[:len(rows)]]
        if trim_KV:K=K[start:];V=V[start:];actual_masks=[mask[:,start:] for mask in actual_masks]
        for i in range(2):
            score=(state@Wq[i])@K.T;score=np.where(actual_masks[i],score,-np.inf);score-=score.max(-1,keepdims=True)
            probability=np.exp(score);probability/=probability.sum(-1,keepdims=True)
            state=np.tanh(state+probability@V@Wo[i])
        values=state[:-1] if selected else state[start:-1]
        return values,float((values*incoming).sum())
    native,loss=forward(X,Wk,Wv,False);selected,selected_loss=forward(X,Wk,Wv,True)
    assert np.max(np.abs(native-selected))<=1e-12 and abs(loss-selected_loss)<=1e-12
    wrong,_=forward(X,Wk,Wv,True,wrong_mask=True);trimmed,_=forward(X,Wk,Wv,True,trim_KV=True)
    assert np.max(np.abs(native-wrong))>1e-8 and np.max(np.abs(native-trimmed))>1e-8
    def numerical_gradient(which,selected):
        value=(X,Wk,Wv)[which];gradient=np.empty_like(value);step=1e-6
        for index in np.ndindex(value.shape):
            original=value[index];value[index]=original+step;above=forward(X,Wk,Wv,selected)[1]
            value[index]=original-step;below=forward(X,Wk,Wv,selected)[1];value[index]=original
            gradient[index]=(above-below)/(2*step)
        return gradient
    gradients=[]
    for which,name in enumerate(('full_prefix_input','full_producer_K_projection','full_producer_V_projection')):
        n=numerical_gradient(which,False);s=numerical_gradient(which,True);delta=np.max(np.abs(n-s));assert delta<=1e-8
        gradients.append(dict(name=name,max_absolute_difference=float(delta),nonzero=bool((n!=0).any())))
        if which==0:assert np.linalg.norm(s[:start])>1e-8 and np.max(np.abs(s[-1]))<=1e-8
    report=dict(passed=True,candidate=pin(candidate),proof_source=pin(Path(__file__)),pinned_model_source=pin(source),source_compile_proof=compile_proof,pinned_GRPO_source=pin(grpo_source),GRPO_compile_proof=grpo_compile_proof,wrong_source_rejections=wrong_source_rejections,retained_preliminary_unfrozen_readout=preliminary,
        ordinary_path_all_object_identities_preserved=True,indices_masks_RoPE_PLE_suffix_views=True,explicit_private_scoring_handoff=True,unsupported_consumers_rejected=negatives,
        mock_graph=dict(sequence_rows=S,returned_rows=Q,used_loss_rows=Q-1,source_selected_offset=start,full_KV_retained=True,output_max_absolute_difference=float(np.max(np.abs(native-selected))),
            full_prompt_and_producer_gradient_checks=gradients,wrong_left_aligned_mask_is_detected=True,trimmed_prompt_KV_is_detected=True,future_unused_prefix_input_gradient_zero=True,
            precision='CPU NumPy float64 mathematical mock + finite-difference VJPs only; not real Gemma/PyTorch/BF16 numerical qualification.'),
        actual_model_framework_GPU_Docker_queue_calls=0,source_runtime_bindings=False,existing_source_mutation=False,CPU_ids=[44],wall_seconds=time.monotonic()-began,
        qualification=dict(source_dependency=True,CPU_mock_dependency=True,actual_model_numerical=False,producer_autograd_checkpoint_runtime=False,quality=False,MFU=False,speedup=False))
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(OUT)))
if __name__=='__main__':main()

"""Retained actual selected-score VJP comparison; no reward or optimizer update."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(plan,output):
    assert plan['dispatch_allowed'] and os.environ['CUDA_VISIBLE_DEVICES']==plan['uuid']
    assert len(os.sched_getaffinity(0))==4
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    from pm_sft_pcie_controller_v1 import inherited_leases,LAB,sample,owner_gate
    inherited_leases(LAB,[plan['uuid']])
    before = sample(LAB)
    graphics = {owner['pid'] for owner in before['gpus'][2]['owners'] if owner['type']=='G'}
    owner_gate(before,2,graphics,set())
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Retained VJP screen120s')))
    signal.alarm(120)
    import torch
    import e2b_grpo_native_v5 as native
    import e2b_attention_candidate_v2_integration as attention
    from e2b_full_cycle_learner_v3 import load_adapter
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(22*2**30/torch.cuda.get_device_properties(0).total_memory)
    for owner,name in native.PRECISION_FLAGS:
        setattr(owner,name,False)
    episode = json.loads(Path(plan['episode']).read_text())
    segment = native.objective.Segment.from_dict(episode['segments'][0])
    assert len(segment.input_ids)==1530 and segment.action_count==254
    assert episode['reward']==0. and episode['actor_identity']['adapter_sha256']==plan['adapter_sha256']
    output.mkdir(exist_ok=False)
    thresholds = dict(relative_L2=.01,coordinate_abs_reference=.03,coordinate_global_RMS=.003,outliers=0)
    (output/'declared-thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    policy = native.make_policy(device='cuda:0')
    load_adapter(policy,native,plan['adapter'],plan['adapter_sha256'])
    selected = [(name,p) for name,p in policy.named_parameters() if p.requires_grad]
    assert len(selected)==100
    from safetensors.torch import save_file
    captured = {}
    original_attention = attention.attention_forward
    def capture(module,query,key,value,mask,**kwargs):
        result = original_attention(module,query,key,value,mask,**kwargs)
        layer = module.layer_idx
        if layer in (0,1,4) and layer not in captured:
            captured[layer] = dict(query=query.detach().clone(),key=key.detach().clone(),value=value.detach().clone(),mask=mask.detach().clone())
            def incoming(gradient):
                assert 'incoming' not in captured[layer]
                captured[layer]['incoming'] = gradient.detach().clone()
                return gradient
            result[0].register_hook(incoming)
        return result
    attention.attention_forward = capture
    try:
        with native.arithmetic_context():
            scores = native.score_selected_actions(policy,segment)
            derivatives = torch.autograd.grad(scores,[p for _,p in selected],torch.ones_like(scores))
    finally:
        assert attention.attention_forward is capture
        attention.attention_forward = original_attention
    assert set(captured)=={0,1,4} and all(set(row)=={'query','key','value','mask','incoming'} for row in captured.values())
    assert all(bool(torch.isfinite(value).all()) for row in captured.values() for name,value in row.items() if name!='mask')
    save_file({f'layer{layer}.{name}':value.contiguous() for layer,row in captured.items() for name,value in row.items()},str(output/'represented-attention.safetensors'))
    save_file({'selected_scores':scores.detach().contiguous(),**{name:g.detach().contiguous() for (name,_),g in zip(selected,derivatives)}},str(output/'native-reference.safetensors'))
    torch.cuda.synchronize()
    owner_gate(sample(LAB),2,graphics,{os.getpid()})
    report = dict(passed=True,actual_tokens=1530,selected_tokens=254,layers=[0,1,4],
        actual_represented_attention_tensors=15,finite_adapter_VJPs=100,
        original_reward=0.,optimizer_steps=0,complete_cycles=0,FP64_calls=0,
        scope='Actual original retained TRAIN29 native policy attention Q/K/V, additive masks and incoming unit-selected-score gradients. Observer copies included; no performance claim. References retained for identical-input FP32 operation checks, not a learner update or cycle.')
    (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')



if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:
        run(json.loads(args.plan.read_text()),args.output)
    else:
        print('{"default_off":true,"GPU_calls":0,"optimizer_steps":0}')

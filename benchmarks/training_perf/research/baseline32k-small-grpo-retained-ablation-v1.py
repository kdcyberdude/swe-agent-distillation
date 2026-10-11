"""Retained actual selected-score VJP comparison; no reward or optimizer update."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from contextlib import ExitStack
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
    candidate = load(HERE/'baseline32k-small-grpo-attention-v1.py','retained_compact_attention')
    chunks = load(HERE/'baseline32k-small-sft-mlp-chunks-v1.py','retained_MLP_chunks')
    with native.arithmetic_context():
        native_scores = native.score_selected_actions(policy,segment)
        # Unit incoming scores test a mathematical VJP. Original reward stays0.
        references = torch.autograd.grad(native_scores,[p for _,p in selected],torch.ones_like(native_scores))
    native_scores = native_scores.detach()
    from safetensors.torch import save_file
    # Retain the unchanged control once for this ablation and future CPU reads.
    save_file({'selected_scores':native_scores.contiguous(),**{name:r.contiguous() for (name,_),r in zip(selected,references)}},str(output/'native-reference.safetensors'))
    arms = {}
    for arm in ('attention_only','MLP_only','combined'):
        with ExitStack() as stack:
            if arm in ('attention_only','combined'):
                stack.enter_context(candidate.binding(policy,torch,attention,enabled=True))
            if arm in ('MLP_only','combined'):
                stack.enter_context(chunks.binding(torch,gemma,enabled=True))
            stack.enter_context(native.arithmetic_context())
            scores = native.score_selected_actions(policy,segment)
            derivatives = torch.autograd.grad(scores,[p for _,p in selected],torch.ones_like(scores))
        records = []
        for name,actual,reference in [('selected_scores',scores,native_scores),*[(name,g,r) for (name,_),g,r in zip(selected,derivatives,references)]]:
            actual,reference = actual.detach().float(),reference.detach().float()
            error = actual-reference
            rms = reference.square().mean().sqrt()
            bound = thresholds['coordinate_abs_reference']*reference.abs()+thresholds['coordinate_global_RMS']*rms
            records.append(dict(component=name,finite=bool(torch.isfinite(actual).all()) and bool(torch.isfinite(reference).all()),
                relative_L2=float(error.square().sum().sqrt()/reference.square().sum().sqrt().clamp_min(1e-30)),
                outliers=int((error.abs()>bound).sum()),max_abs_error=float(error.abs().max())))
        torch.cuda.synchronize()
        arms[arm] = dict(records=records,passed=all(row['finite'] and row['relative_L2']<=thresholds['relative_L2'] and row['outliers']==0 for row in records))
        save_file({'selected_scores':scores.detach().contiguous(),**{name:g.detach().contiguous() for (name,_),g in zip(selected,derivatives)}},str(output/(arm+'.safetensors')))
        del scores,derivatives
    owner_gate(sample(LAB),2,graphics,{os.getpid()})
    report = dict(passed=all(arm['passed'] for arm in arms.values()),thresholds=thresholds,arms=arms,actual_tokens=1530,selected_tokens=254,
        original_reward=0.,optimizer_steps=0,complete_cycles=0,FP64_calls=0,
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
        scope='Ablation of retained actual TRAIN29 selected-score/unit VJP: attention only, MLP chunks only and combined versus identical original native control. References retained once. No episode, fabricated q/reward, Adam or cycle; diagnostic native full policy is not a higher-precision absolute reference.')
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

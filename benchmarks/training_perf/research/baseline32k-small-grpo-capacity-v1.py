"""Resident long-document score VJP fit, with no reward, Adam or GRPO cycle."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(plan,output):
    from pm_sft_pcie_controller_v1 import inherited_leases,LAB,sample,owner_gate
    assert plan['dispatch_allowed'] and os.environ['CUDA_VISIBLE_DEVICES']==plan['uuid']
    assert len(os.sched_getaffinity(0))==4
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    prerequisite = json.loads(Path(plan['numerical_result']).read_text())
    assert prerequisite['passed'], 'First evaluate the cheaper operation screen'
    inherited_leases(LAB,[plan['uuid']])
    before = sample(LAB)
    graphics = {o['pid'] for o in before['gpus'][2]['owners'] if o['type']=='G'}
    owner_gate(before,2,graphics,set())
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Learner memory screen180s')))
    signal.alarm(180)
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    phase = 'load'
    try:
        import torch
        from torch.utils.checkpoint import checkpoint
        import e2b_grpo_native_v5 as native
        import e2b_grpo_native_v3 as head
        import e2b_attention_candidate_v2_integration as attention
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(8,9)
        torch.cuda.set_per_process_memory_fraction(22*2**30/torch.cuda.get_device_properties(0).total_memory)
        for owner,name in native.PRECISION_FLAGS:
            setattr(owner,name,False)
        policy = native.make_policy(device='cuda:0')
        policy.train()
        selected = [(name,p) for name,p in policy.named_parameters() if p.requires_grad]
        assert len(selected)==100 and all(p.dtype==torch.bfloat16 for _,p in selected)
        # Explicit byte reservation for future native BF16 Adam moments only.
        # No optimizer exists and no update is performed.
        moments = torch.empty(2*sum(p.numel()*p.element_size() for _,p in selected),device='cuda',dtype=torch.uint8)
        moments.zero_()
        fixture = json.loads(Path(plan['inputs']).read_text())
        example = fixture['examples'][0]
        assert fixture['model']=='e2b' and len(example['input_ids'])==32140
        ids = torch.tensor(example['input_ids'],device='cuda',dtype=torch.long)
        positions = torch.arange(example['loss_start'],len(ids),device='cuda')
        candidate = load(HERE/'baseline32k-small-grpo-attention-v1.py','compact_learner_attention')
        chunks = load(HERE/'baseline32k-small-sft-mlp-chunks-v1.py','resident_frozen_MLP_chunks')
        phase = 'real_long_selected_score_and_unit_VJP'
        with candidate.binding(policy,torch,attention,enabled=True),chunks.binding(torch,gemma,enabled=True),native.arithmetic_context() as calls:
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            values = []
            for group in positions.split(128):
                states,labels = hidden.index_select(0,group-1),ids.index_select(0,group)
                def one_chunk(states,labels):
                    logits = head.ScopedFrozenHead.apply(states,policy.lm_head.weight)
                    cap = policy.config.final_logit_softcapping
                    if cap is not None:
                        logits = torch.tanh(logits/cap)*cap
                    return head.selected(logits,labels)
                values.append(checkpoint(one_chunk,states,labels,use_reentrant=False))
            scores = torch.cat(values)
            derivatives = torch.autograd.grad(scores,[p for _,p in selected],torch.ones_like(scores))
            assert bool(torch.isfinite(scores).all())
            assert len(derivatives)==100 and all(bool(torch.isfinite(g).all()) for g in derivatives)
            assert any(bool(g.ne(0).any()) for g in derivatives)
        torch.cuda.synchronize()
        owner_gate(sample(LAB),2,graphics,{os.getpid()})
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=32*2**30
        report = dict(passed=True,actual_tokens=len(ids),selected_tokens=len(positions),
            finite_adapter_VJPs=len(derivatives),moment_reservation_bytes=moments.numel(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            seconds=time.monotonic()-started,attention_calls=len(calls),optimizer_steps=0,complete_cycles=0,
            numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
            scope='Natural32140-token SFT document through original small-GRPO BF16 body/FP32 stable selected head, compact FP32 attention and resident frozen MLP chunks; unit incoming score VJP and moment byte reservation. No rewards or old q fabricated. This is capacity, not genuine GRPO training or a600s baseline.')
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps(dict(passed=False,phase=phase,error=type(error).__name__+': '+str(error),seconds=time.monotonic()-started),indent=2)+'\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.run:
        run(json.loads(args.plan.read_text()),args.output)
    else:
        print('{"default_off":true,"GPU_calls":0,"GRPO_updates":0}')

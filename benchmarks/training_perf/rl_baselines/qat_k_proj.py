"""Inference-only token tiles for native frozen K projections at32K."""
from qat_concat import chunk_output


def install(torch, policy, audit, output, references=None):
    saved, gates = [], {}
    for name,module in policy.named_modules():
        if not name.endswith('.self_attn.k_proj'):
            continue
        if not hasattr(module,'_actor_native_marlin_spec') or module.weight.requires_grad:
            raise ValueError('Only the original frozen native K projection is supported')
        original = module.forward
        def routed(inputs,original=original,module=module):
            if torch.is_grad_enabled() or inputs.shape[-2]<=1024:
                return original(inputs)
            key = str(tuple(module.weight.shape))
            if key not in gates:
                # Preserve an actual full-prefill native call, at the first
                # occurrence of each shape before caches approach their peak.
                native = original(inputs)
                candidate = chunk_output(torch,inputs,original,original,-2)
                indices = torch.linspace(0,inputs.shape[-2]-1,257,device=inputs.device).long()
                indices = torch.unique(torch.cat([indices,torch.tensor([1023,1024,inputs.shape[-2]-1],device=inputs.device)]))
                represented = inputs[:,indices].detach().cpu()
                weight = (references[key] if references is not None else module.weight).detach().cpu()
                reference = represented.double() @ weight.double().T
                comparisons = {}
                for label,actual in [('native',native),('candidate',candidate)]:
                    sample = actual[:,indices].cpu().double()
                    difference = (sample-reference).abs()
                    relative = float(difference.norm()/reference.norm())
                    comparisons[label] = dict(relative_l2=relative,limit=.02,
                        max_absolute_error=float(difference.max()),
                        p99_absolute_error=float(torch.quantile(difference.flatten(),.99)),passed=relative<=.02)
                difference_squared, native_squared, finite = 0.,0.,True
                for a,b in zip(native.split(1024,dim=-2),candidate.split(1024,dim=-2)):
                    difference_squared += float((a.float()-b.float()).square().sum())
                    native_squared += float(a.float().square().sum())
                    finite &= bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
                delta = (difference_squared/native_squared)**.5
                passed = finite and delta<=.01 and all(r['passed'] for r in comparisons.values())
                gates[key] = dict(passed=passed,finite=finite,actual_prefill_tokens=inputs.shape[-2],
                    reference_rows=len(indices),native_vs_candidate_relative_l2=delta,native_vs_candidate_limit=.01,
                    against_fp64=comparisons,inference_only=True,learner_unchanged=True)
                audit['qat_frozen_k_projection_gates'] = dict(gates)
                torch.save(dict(input=represented,weight=weight,indices=indices.cpu(),reference=reference,
                    native=native[:,indices].cpu(),candidate=candidate[:,indices].cpu(),
                    native_weight_spec=module._actor_native_marlin_spec),
                    output/('qat-k-'+str(module.weight.shape[0])+'-retained-input.pt'))
                if not passed:
                    raise ValueError('Native frozen K token tiles failed FP64 qualification: '+str(gates[key]))
                return candidate
            return chunk_output(torch,inputs,original,original,-2)
        saved.append((module,original));module.forward = routed
    if len(saved)!=60:
        raise ValueError('Expected60 original QAT K projections')
    audit['qat_frozen_k_inference_chunk'] = 1024
    def restore():
        for module,original in saved:
            module.forward = original
    return restore

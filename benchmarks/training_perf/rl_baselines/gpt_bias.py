"""Bound expert bias/LoRA staging without changing GEMMs or rounding order."""
import ast
import inspect
from types import MethodType


def operator(torch):
    class BiasRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, bias, indices):
            if bias.requires_grad:
                raise ValueError('Only frozen expert bias may use bounded staging')
            ctx.mark_dirty(value)
            for start in range(0,len(value),512):
                value[start:start+512].add_(bias.index_select(0,indices[start:start+512]).to(value.dtype))
            return value

        @staticmethod
        def backward(ctx, incoming):
            return incoming, None, None
    return BiasRows.apply


def scaled_operator(torch):
    class ScaledRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, delta, scaling):
            ctx.scaling = scaling
            ctx.mark_dirty(value)
            for start in range(0,len(value),512):
                value[start:start+512].add_(delta[start:start+512]*scaling)
            return value

        @staticmethod
        def backward(ctx, incoming):
            return incoming, incoming*ctx.scaling, None
    return ScaledRows.apply


def qualify(torch, apply, value, bias, indices, output):
    with torch.enable_grad():
        sample = value[:min(len(value),2048)].detach()
        selected = indices[:len(sample)]
        native_input = sample.clone().requires_grad_()
        candidate_input = sample.clone().requires_grad_()
        native = native_input + bias.index_select(0,selected).to(sample.dtype)
        candidate = apply(candidate_input.clone(),bias,selected)
        generator = torch.Generator(device=value.device).manual_seed(876)
        incoming = torch.randn(sample.shape,device=sample.device,dtype=sample.dtype,generator=generator)
        native_gradient, = torch.autograd.grad(native,native_input,incoming)
        candidate_gradient, = torch.autograd.grad(candidate,candidate_input,incoming)
        reference = sample.double()+bias.index_select(0,selected).double()
        difference = (candidate.double()-reference).abs()
        relative = float(difference.norm()/reference.norm())
        record = dict(relative_l2_against_fp64=relative,limit=.02,
            represented_native_forward_exact=bool(torch.equal(native,candidate)),
            represented_native_backward_exact=bool(torch.equal(native_gradient,candidate_gradient)),
            backward_against_fp64_exact=bool(torch.equal(candidate_gradient.double(),incoming.double())),
            max_absolute_error=float(difference.max()),
            p99_absolute_error=float(torch.quantile(difference.flatten(),.99)),
            finite=bool(torch.isfinite(candidate).all()),frozen_bias=True)
        record['passed'] = (relative<=.02 and record['finite'] and
            all(record[k] for k in ('represented_native_forward_exact','represented_native_backward_exact',
                                   'backward_against_fp64_exact')))
        torch.save(dict(input=sample.cpu(),bias=bias.cpu(),indices=selected.cpu(),incoming=incoming.cpu()),
                   output/('gpt-bias-'+str(bias.shape[-1])+'-retained-input.pt'))
        if not record['passed']:
            raise ValueError('Frozen expert bias placement qualification failed: '+str(record))
    return record


def qualify_scaled(torch, apply, value, delta, scaling, output):
    with torch.enable_grad():
        sample, change = value[:min(len(value),2048)].detach(),delta[:min(len(value),2048)].detach()
        x,y = sample.clone().requires_grad_(),change.clone().requires_grad_()
        native = x+y*scaling
        candidate = apply(x.clone(),y,scaling)
        generator = torch.Generator(device=value.device).manual_seed(884)
        incoming = torch.randn(sample.shape,device=sample.device,dtype=sample.dtype,generator=generator)
        old_grad = torch.autograd.grad(native,(x,y),incoming)
        new_grad = torch.autograd.grad(candidate,(x,y),incoming)
        reference = sample.double()+change.double()*scaling
        difference = (candidate.double()-reference).abs()
        relative = float(difference.norm()/reference.norm())
        expected = (incoming.double(),incoming.double()*scaling)
        backward_error = max(float((g.double()-r).norm()/r.norm()) for g,r in zip(new_grad,expected))
        record = dict(relative_l2_against_fp64=relative,forward_limit=.02,
            backward_relative_l2_against_fp64=backward_error,backward_limit=.01,
            represented_native_forward_exact=bool(torch.equal(native,candidate)),
            represented_native_backward_exact=all(torch.equal(a,b) for a,b in zip(old_grad,new_grad)),
            max_absolute_error=float(difference.max()),p99_absolute_error=float(torch.quantile(difference.flatten(),.99)),
            finite=bool(torch.isfinite(candidate).all()) and all(bool(torch.isfinite(g).all()) for g in new_grad),
            scaling=float(scaling))
        record['passed'] = (relative<=.02 and backward_error<=.01 and record['finite'] and
            record['represented_native_forward_exact'] and record['represented_native_backward_exact'])
        torch.save(dict(input=sample.cpu(),delta=change.cpu(),scaling=scaling,incoming=incoming.cpu()),
                   output/('gpt-lora-add-'+str(value.shape[-1])+'-retained-input.pt'))
        if not record['passed']:
            raise ValueError('Native LoRA accumulation staging qualification failed: '+str(record))
        return record


def stage_gate_bias(source):
    tree = ast.parse(source)
    biases, additions = 0,0
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and any(isinstance(n,ast.Assign) and
                any(isinstance(t,ast.Name) and t.id=='bias_expanded' for t in n.targets) for n in node.body):
            target = next((t.id for n in node.body if isinstance(n,ast.Assign) for t in n.targets
                           if isinstance(t,ast.Name) and t.id in ('mm1_out','mm2_out')),None)
            if target is None:
                continue
            bias = 'gate_up_proj_bias' if target=='mm1_out' else 'down_proj_bias'
            node.body = [ast.parse('sorted_expert_ids = flat_top_k[sorted_indices]').body[0],
                         ast.parse(f'{target} = bounded_bias({target}, self.{bias}, sorted_expert_ids)').body[0]]
            biases += 1
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            target = node.targets[0].id
            if target in ('mm1_out','mm2_out') and ast.unparse(node.value)==f'{target} + lora_delta * scaling':
                node.value = ast.parse(f'bounded_scaled_add({target}, lora_delta, scaling)',mode='eval').body
                additions += 1
    if biases!=2 or additions!=2:
        raise ValueError('Expected exactly two original expert bias blocks and two LoRA accumulations')
    return ast.fix_missing_locations(tree)


def install(torch, model, audit, output):
    from unsloth_zoo.temporary_patches import moe_utils
    native = moe_utils.forward_native_grouped_mm
    apply, scaled, gates, scaled_gates = operator(torch),scaled_operator(torch),{},{}
    def bounded_bias(value,bias,indices):
        key = str(tuple(bias.shape))
        if key not in gates:
            gates[key] = qualify(torch,apply,value,bias,indices,output)
            audit['gpt_expert_bias_gates'] = dict(gates)
        return apply(value,bias,indices)
    def bounded_scaled_add(value,delta,scaling):
        key = str(value.shape[-1])+':'+str(scaling)
        if key not in scaled_gates:
            scaled_gates[key] = qualify_scaled(torch,scaled,value,delta,scaling,output)
            audit['gpt_lora_accumulation_gates'] = dict(scaled_gates)
        return scaled(value,delta,scaling)
    tree = stage_gate_bias(inspect.getsource(native))
    namespace = dict(native.__globals__,bounded_bias=bounded_bias,bounded_scaled_add=bounded_scaled_add)
    exec(compile(ast.fix_missing_locations(tree),'<bounded-frozen-expert-bias>','exec'),namespace)
    candidate = namespace[native.__name__]
    saved = []
    for module in model.modules():
        if type(module).__name__=='GptOssExperts':
            original = module.forward
            if getattr(original,'__func__',None) is not native or any(b.requires_grad for b in
                    (module.gate_up_proj_bias,module.down_proj_bias)):
                raise ValueError('Only original frozen-bias GPT expert forward is supported')
            saved.append((module,original))
            module.forward = MethodType(candidate,module)
    if len(saved)!=24:
        raise ValueError('Expected24 original GPT expert modules')
    audit['gpt_expert_bias_staging_rows'] = 512
    def restore():
        for module,original in saved:
            module.forward = original
    return restore

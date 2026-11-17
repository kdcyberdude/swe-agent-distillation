"""Opt-in, process-local E4B kernels; installed package files stay unchanged."""
from contextlib import ExitStack
import inspect
import os
import re


def text_mlps(model):
    modules = [(name, module) for name, module in model.named_modules()
               if re.search(r'\.language_model\.layers\.\d+\.mlp$', name)]
    if len(modules) != 42:
        raise ValueError('Expected the42 E4B text MLPs')
    return modules


def install(model, backend, unbind=False, tail=False, tf32=False):
    stack = ExitStack()
    report = dict(backend=backend, unbind=unbind, owners=[], sparse_stats={}, enabled=True, tf32=tf32)
    originals = {}
    try:
        model._e4b_kernel_report=report
        stack.callback(delattr,model,'_e4b_kernel_report')
        if unbind:
            from transformers.models.gemma4 import modeling_gemma4
            from small_sft_unbind_inputs import binding
            report['routing'] = stack.enter_context(binding(modeling_gemma4, enabled=True))
        if backend != 'native':
            modules = text_mlps(model)
            for name, module in modules:
                slot = ('_old_forward' if '_hf_hook' in module.__dict__ and '_old_forward' in module.__dict__
                        else '_unsloth_forward' if hasattr(module, '_unsloth_forward') else 'forward')
                originals[name] = getattr(module, slot)
                report['owners'].append(dict(name=name, slot=slot,
                    source=inspect.getsourcefile(inspect.unwrap(originals[name]))))
            if backend in ('fused-mlp','fused-sparse-mlp'):
                from unsloth.models.llama import _install_fused_lora_mlp
                from unsloth.kernels.fast_lora import apply_lora_mlp_geglu_approx
                for name, module in modules:
                    if module.config.hidden_activation != 'gelu_pytorch_tanh':
                        raise ValueError('Fused E4B MLP requires the native GELU-tanh activation')
                    keys = ('forward','_old_forward','_unsloth_forward','_unsloth_forward_before_fused_lora')
                    before = {key: module.__dict__[key] for key in keys if key in module.__dict__}
                    def restore(module=module, before=before, keys=keys):
                        for key in keys:
                            if key in before:setattr(module,key,before[key])
                            else:module.__dict__.pop(key,None)
                    stack.callback(restore)
                    def training_forward(self, x, native=originals[name]):
                        return apply_lora_mlp_geglu_approx(self,x) if self.training and report['enabled'] else native(x)
                    _install_fused_lora_mlp(module, training_forward)
                report['arithmetic'] = 'Exact CT base and FP32 adapter/optimizer storage; grouped kernel computes adapter products at BF16 boundaries. Fresh precision and quality qualification required.'
            if backend in ('native-sparse-mlp','fused-sparse-mlp'):
                from types import MethodType
                from e4b_sparse_mlp import apply_sparse_mlp
                for index,(name,module) in enumerate(modules):
                    if index<24:continue
                    slot=report['owners'][index]['slot']
                    previous=getattr(module,slot)
                    stack.callback(setattr,module,slot,previous)
                    parameters=tuple(p for projection in (module.gate_proj,module.up_proj,module.down_proj)
                        for adapter in projection.active_adapters
                        for p in (projection.lora_A[adapter].weight,projection.lora_B[adapter].weight))
                    if len(parameters)!=6:raise ValueError('Sparse MLP requires six trainable adapters')
                    coefficient=6*module.gate_proj.in_features*module.gate_proj.out_features+4*sum(p.numel() for p in parameters)
                    stats=report['sparse_stats'].setdefault(name,dict(saved_flops_per_row=coefficient))
                    def sparse_forward(self,x,native=previous,parameters=parameters,stats=stats):
                        return apply_sparse_mlp(native,x,parameters,stats) if self.training and report['enabled'] else native(x)
                    setattr(module,slot,MethodType(sparse_forward,module))
                report['sparse_scope']='Exact nonzero incoming-gradient rows in shared-KV layers24-41; full native forward and all six adapter gradients retained.'
            if backend not in ('fused-mlp','native-sparse-mlp','fused-sparse-mlp'):
                raise ValueError('Unknown E4B kernel backend: '+backend)
        if tail:
            from e4b_tail_queries import binding
            tail_report=report.setdefault('tail',dict(enabled=True))
            stack.enter_context(binding(model,enabled=True,control=tail_report))
            model._e4b_tail_queries=True
            stack.callback(delattr,model,'_e4b_tail_queries')
            modules=dict(model.named_modules())
            for name,stats in tail_report['layers'].items():
                layer=modules[name]
                h=layer.mlp.gate_proj.in_features
                width=layer.mlp.gate_proj.out_features
                q=layer.self_attn.q_proj.out_features
                ple=layer.hidden_size_per_layer_input
                params=sum(p.numel() for p in layer.parameters() if p.requires_grad)
                stats.update(saved_flops_per_row=2*(4*h*q+6*h*width+4*h*ple)+6*params,
                    saved_flops_per_causal_pair=12*q)
        if tf32:
            import torch
            from types import MethodType
            from e4b_tf32_lora import apply_tf32_linear
            overrides={k:os.environ[k] for k in ('NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') if k in os.environ}
            if overrides:raise ValueError('TF32 qualification requires unset backend overrides: '+str(overrides))
            report['native_matmul_precision']=torch.get_float32_matmul_precision()
            if report['native_matmul_precision']!='highest':raise ValueError('Common native precision must be highest')
            # Changing precision inside a compiled block can demote its forward
            # after checkpoint tensors were saved. Use one stable eager path.
            report['tf32_block_compile']='disabled for stable checkpoint replay'
            for name,module in model.named_modules():
                if not re.search(r'\.language_model\.layers\.\d+$',name):continue
                if '_unsloth_block_mode' in module.__dict__:
                    stack.callback(setattr,module,'_unsloth_block_mode',module._unsloth_block_mode)
                else:stack.callback(module.__dict__.pop,'_unsloth_block_mode',None)
                module._unsloth_block_mode=0
            projections=[(n,m) for n,m in model.named_modules()
                if re.search(r'\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$',n)
                and hasattr(m,'lora_A')]
            if len(projections)!=258:raise ValueError('Expected all258 E4B LoRA projections')
            report['tf32_owners']=[]
            stats=report.setdefault('tf32_stats',{})
            for name,module in projections:
                active=module.active_adapters
                if len(active)!=1 or module.merged or module.disable_adapters or module.lora_variant:
                    raise ValueError('TF32 requires one active, unmerged vanilla adapter')
                adapter=active[0]
                a,b=module.lora_A[adapter],module.lora_B[adapter]
                dropout=module.lora_dropout[adapter]
                if any(m.bias is not None or m.weight.dtype!=torch.float32 for m in (a,b)):
                    raise ValueError('TF32 adapter linear must be bias-free FP32')
                if getattr(dropout,'p',0)!=0:raise ValueError('TF32 requires zero adapter dropout')
                native=module.forward
                owned='forward' in module.__dict__
                if owned:stack.callback(setattr,module,'forward',native)
                else:stack.callback(module.__dict__.pop,'forward',None)
                def tf32_forward(self,x,*args,native=native,adapter=adapter,**kwargs):
                    if not self.training or not report['enabled'] or args or kwargs:
                        return native(x,*args,**kwargs)
                    result=self.base_layer(x)
                    a,b=self.lora_A[adapter],self.lora_B[adapter]
                    hidden=apply_tf32_linear(x.to(a.weight.dtype),a.weight,stats)
                    delta=apply_tf32_linear(hidden,b.weight,stats)
                    return (result.to(a.weight.dtype)+delta*self.scaling[adapter]).to(result.dtype)
                # The generated Unsloth forward calls matrices directly, bypassing
                # nn.Linear.forward. Keep the precision scope out of block tracing.
                module.forward=MethodType(torch.compiler.disable(tf32_forward),module)
                report['tf32_owners'].append(name)
        return stack, report, originals
    except BaseException:
        stack.close()
        raise


def sparse_saved_work(report):
    return sum(stats.get('skipped_rows',0)*stats['saved_flops_per_row']
        for stats in report.get('sparse_stats',{}).values())


def tail_saved_work(report):
    return sum(stats.get('forward_pruned_rows',0)*stats['saved_flops_per_row']+
        stats.get('forward_pruned_causal_pairs',0)*stats['saved_flops_per_causal_pair']
        for stats in report.get('tail',{}).get('layers',{}).values())


def verify_checkpoint_owner(model):
    report=getattr(model,'_e4b_kernel_report',{})
    if not report or 'checkpoint_owners' in report:return
    owners=[]
    for name,module in model.named_modules():
        if not re.search(r'\.language_model\.layers\.\d+$',name):continue
        checkpoint=getattr(module,'_gradient_checkpointing_func',None)
        owners.append(dict(name=name,enabled=getattr(module,'gradient_checkpointing',False),
            use_reentrant=getattr(checkpoint,'keywords',{}).get('use_reentrant'),
            source=inspect.getsourcefile(getattr(checkpoint,'func',checkpoint))))
    report['checkpoint_owners']=owners
    if report.get('tf32') and (len(owners)!=42 or any(not o['enabled'] or o['use_reentrant'] is not False for o in owners)):
        raise ValueError('TF32 adapter primitive requires the actual nonreentrant E4B checkpoint owner')

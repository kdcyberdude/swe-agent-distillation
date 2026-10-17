"""Retain small rank32 Q/V intermediates within the existing one-layer replay."""
from contextlib import contextmanager
import inspect
import os
import textwrap
from types import FunctionType,MethodType

try:
    from . import large_sft_native_gelu_product_run as parent
except ImportError:
    import large_sft_native_gelu_product_run as parent

base=parent.base
REPORTS=[]
BEFORE='''        if torch.is_grad_enabled():
            value = checkpoint(self._original_forward, self, part,
                use_reentrant=False, preserve_rng_state=False)
        else:
            value = self._original_forward(self, part)
'''
AFTER='''        value = self._original_forward(self, part)
'''


def source(original):
    rendered=textwrap.dedent(inspect.getsource(original))
    assert rendered.count(BEFORE)==1 and rendered.count('inputs.split(TOKEN_CHUNK, dim=-2)')==1
    changed=rendered.replace(BEFORE,AFTER)
    assert changed.replace(AFTER,BEFORE)==rendered, 'Only nested checkpoint removed; original BF16 LoRA expression and1024 tiles kept'
    return changed


@contextmanager
def scoped():
    paired=parent.paired
    original_scope=paired.group1.mlp_binding
    @contextmanager
    def binding(policy,torch,weights,*,enabled=False):
        with original_scope(policy,torch,weights,enabled=enabled) as stats:
            row=dict(objective=len(REPORTS),modules=0,calls=0,forward_calls=0,replay_calls=0,
                rank32_intermediates_retained=True,physical_projection_rows=1024,closed=False)
            REPORTS.append(row);restores=[]
            for layer in policy.text_model.layers:
                for name in ('q_proj','v_proj'):
                    module=getattr(layer.self_attn,name)
                    if module is None:continue
                    original=module.forward
                    assert original.__func__.__qualname__=='RecomputedLoRA.forward'
                    assert module._original_forward.__name__=='bf16_lora_forward'
                    assert module.lora_A.weight.shape[0]==module.lora_B.weight.shape[1]==32
                    namespace=dict(original.__func__.__globals__)
                    exec(compile(source(original.__func__),__file__+':retained_qv_inverse','exec'),namespace)
                    selected=namespace['forward']
                    def forward(_module,inputs,_selected=selected):
                        stage=weights.cursor.stage
                        assert stage in ('forward','recompute')
                        row['calls']+=1
                        row['forward_calls' if stage=='forward' else 'replay_calls']+=1
                        return _selected(_module,inputs)
                    replacement=MethodType(forward,module)
                    module.forward=replacement
                    restores.append((module,original,replacement));row['modules']+=1
            assert row['modules']==110
            try:yield stats
            finally:
                for module,original,replacement in reversed(restores):
                    assert module.forward is replacement
                    module.forward=original
            assert row['forward_calls']==row['replay_calls']==110 and row['calls']==220
            row['closed']=True
    paired.group1.mlp_binding=binding
    try:yield
    finally:
        assert paired.group1.mlp_binding is binding
        paired.group1.mlp_binding=original_scope


def rank_main(plan,output):
    try:
        with scoped():result=parent.rank_main(plan,output)
        assert len(REPORTS)==3 and all(r['closed'] for r in REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.retained-QV.json',REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['retain_QV_rank32_intermediates'] is True and plan['group_size']==1
    assert plan['operation']['actual_tokens']==[32140,32101,32212,32142,32078,32157]
    return plan


if __name__=='__main__':
    group2=parent.paired.group1.group2
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()

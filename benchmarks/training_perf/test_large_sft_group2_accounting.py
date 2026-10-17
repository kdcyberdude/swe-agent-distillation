from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_group2 as group2
from benchmarks.training_perf import large_sft_run as base


class Weight:
    def __init__(self,shape,requires_grad=True):self.shape=shape;self.requires_grad=requires_grad
    def numel(self):
        result=1
        for n in self.shape:result*=n
        return result


@pytest.mark.parametrize('tokens,targets',[(32140,436),(32101,1396),(32212,47),(32142,44),(32078,40),(32157,64)])
def test_original_four_layer_and_two_layer_credit_agree_exactly_for_actual_recipe_geometry(tokens,targets):
    observer=base.load(base.RESEARCH/'baseline32k-SFT600-observer-v1.py','group2_accounting_control')
    shapes={};modules=[];layers=[]
    for i in range(60):
        global_layer=i%6==5;qout,kout=(16384,2048) if global_layer else (8192,4096)
        sizes=dict(q_proj=(qout,5376),k_proj=(kout,5376),o_proj=(5376,qout),
                   gate_proj=(21504,5376),up_proj=(21504,5376),down_proj=(5376,21504))
        if not global_layer:sizes['v_proj']=(4096,5376)
        for name,shape in sizes.items():shapes[('frozen',f'model.language_model.layers.{i}.{name}')]=shape
        for name in ('q_proj',) if global_layer else ('q_proj','v_proj'):
            outputs,inputs=sizes[name]
            module=SimpleNamespace(lora_A=SimpleNamespace(weight=Weight((32,inputs))),
                                   lora_B=SimpleNamespace(weight=Weight((outputs,32))))
            modules.append((f'text_model.layers.{i}.self_attn.{name}',module))
        layers.append(SimpleNamespace(self_attn=SimpleNamespace(head_dim=512 if global_layer else 256)))
    policy=SimpleNamespace(text_model=SimpleNamespace(layers=layers,
        config=SimpleNamespace(num_hidden_layers=60,num_kv_shared_layers=0,sliding_window=1024,num_attention_heads=32,
            layer_types=['full_attention' if i%6==5 else 'sliding_attention' for i in range(60)]),
        embed_tokens=SimpleNamespace(weight=Weight((262144,5376),False))),
        lm_head=SimpleNamespace(weight=Weight((262144,5376),False)),named_modules=lambda:iter(modules))
    old,head=observer.large_split(policy,SimpleNamespace(shapes=shapes),tokens,targets)
    new,new_head=group2.split(observer.large_split)(policy,SimpleNamespace(shapes=shapes),tokens,targets)
    assert head==new_head and len(new)==30 and len(old)==15
    for start,pair in old.items():
        assert pair==[new[start][k]+new[start+2][k] for k in (0,1)]
    assert sum(map(sum,old.values()))+2*head==sum(map(sum,new.values()))+2*new_head

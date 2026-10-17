import builtins
import json
from types import FunctionType,SimpleNamespace

import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_actual_global59_probe as candidate


def test_actual_global_source_preserves_global_geometry_and_original_byte_gates():
    captured=[]
    def compile_final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_actual.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=compile_final)},'compile_actual')
    original=candidate.actual.cached.parent.global_probe.source()
    compiler(original,'actual_global59','exec');assert len(captured)==1;source=captured[0]
    for text in ["policy.text_model.layers[59].named_parameters()",'assert len(selected)==2',
                 "'full_attention')",'execution=layer.Layer(torch,policy,59,native,total,positions)',
                 "root=_actual_case.load_tensor(plan,'root').cuda()",'LoRA_B_operation_override=0.',
                 "passed=report['native_training_bridge']['passed']",
                 "assert bits,'Full versus token layer output bytes differ'",
                 "assert bits,'Full versus token layer input-gradient bytes differ'",
                 "assert all(row['all_gradient_bytes'] for row in parameter_checks)"]:
        assert text in source


def test_global_native_bridge_checks_both_LoRA_gradients_and_actual_input_derivative(tmp_path):
    gx=torch.ones((1,2,4),dtype=torch.bfloat16)
    gradients=[torch.zeros((2,4),dtype=torch.bfloat16),torch.ones((4,2),dtype=torch.bfloat16)]
    grad_path=tmp_path/'grad.safetensors';save_file(dict(g0=gradients[0],g1=gradients[1]),str(grad_path))
    input_path=tmp_path/'input.safetensors';save_file(dict(input_gradient=gx),str(input_path))
    names=['self_attn.q_proj.lora_A.weight','self_attn.q_proj.lora_B.weight']
    data=dict(layer=59,tensors=dict(input_gradient=dict(path=str(input_path))),
        native_parameter_gradients=dict(path=str(grad_path)),
        parameters=[dict(name='text_model.layers.59.'+name,key=f'g{i}') for i,name in enumerate(names)])
    path=tmp_path/'case.json';path.write_text(json.dumps(data));plan=dict(actual_native_case=dict(path=str(path)))
    selected=[(name,None) for name in names]
    assert candidate.bridge(torch,plan,gx,selected,gradients)['passed']
    bad=candidate.bridge(torch,plan,gx,selected,[gradients[0],gradients[1]*2])
    assert not bad['passed'] and len(bad['actual_native_parameter_gradients'])==2

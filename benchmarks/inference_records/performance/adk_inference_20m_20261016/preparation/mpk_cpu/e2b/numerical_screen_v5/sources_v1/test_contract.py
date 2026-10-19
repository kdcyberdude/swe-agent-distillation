"""CPU metadata/source contracts only; fixtures are never model inference."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from screen import validate_metadata
ROOT=Path(__file__).resolve().parents[5]
class TensorMetadata:
    def __init__(self,shape,dtype='torch.bfloat16'):self.shape=shape;self.dtype=dtype
    def is_contiguous(self):return True

def metadata_fixture():
    t=TensorMetadata;rows={}
    for layer,n in ((0,12288),(15,24576)):
        p=f'language_model.model.layers.{layer}'
        rows[p+'.pre_feedforward_layernorm']={'x':t((1,1536)),'weight':t((1536,)),'native':t((1,1536)),'dispatch':'RMSNorm.forward_native'}
        rows[p+'.mlp.gate_up_proj']={'x':t((1,1536)),'weight':t((n,1536)),'native':t((1,n)),'quant_method':'UnquantizedLinearMethod'}
        rows[p+'.mlp.act_fn']={'x':t((1,n)),'native':t((1,n//2)),'dispatch':'GeluAndMul.forward_native'}
    for layer,d in ((0,256),(4,512)):
        rows[f'language_model.model.layers.{layer}.self_attn.rotary_emb']={'q':t((1,8*d)),'q_out':t((1,8*d)),'k':t((1,d)),'k_out':t((1,d)),'positions':t((1,),'torch.int64'),'cos_sin':t((131072,d))}
    return rows
class Contract(unittest.TestCase):
    def setUp(self):self.config=json.loads((ROOT/'models/gemma-4-E2B-it/config.json').read_text())
    def test_real_config_shape_binding(self):
        self.assertEqual(hashlib.sha256((ROOT/'models/gemma-4-E2B-it/config.json').read_bytes()).hexdigest(),'1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330')
        self.assertTrue(validate_metadata(metadata_fixture(),self.config))
    def test_reject_changed_model_precision_or_shape(self):
        for key,value in [('weight',TensorMetadata((12288,1536),'torch.float32')),('x',TensorMetadata((2,1536)))]:
            rows=metadata_fixture();rows['language_model.model.layers.0.mlp.gate_up_proj'][key]=value
            with self.assertRaises(ValueError):validate_metadata(rows,self.config)
    def test_reject_unobserved_dispatch_and_quant_substitution(self):
        rows=metadata_fixture();rows['language_model.model.layers.0.mlp.act_fn']['dispatch']=None
        with self.assertRaises(ValueError):validate_metadata(rows,self.config)
        rows=metadata_fixture();rows['language_model.model.layers.15.mlp.gate_up_proj']['quant_method']='FakeDenseMethod'
        with self.assertRaises(ValueError):validate_metadata(rows,self.config)
    def test_actual_native_source_paths_and_two_gelu_dispatches(self):
        model=(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py').read_text()
        self.assertEqual(hashlib.sha256(model.encode()).hexdigest(),'16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3')
        self.assertIn('self.pre_feedforward_layernorm(hidden_states)',model)
        activation=ast.parse((ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/activation.py').read_text())
        cls=next(x for x in activation.body if isinstance(x,ast.ClassDef) and x.name=='GeluAndMul')
        methods={x.name for x in cls.body if isinstance(x,ast.FunctionDef)}
        self.assertTrue({'forward_native','forward_cuda'}<=methods)
if __name__=='__main__':unittest.main()

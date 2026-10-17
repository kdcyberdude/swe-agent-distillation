"""Actual wrapper AST control flow, stdlib metadata protocols only.

No Torch/vLLM import, numerical tensors, model, CUDA or generated text. These
fixtures prove source guards/delegation and scope, never inference correctness.
"""
import ast,importlib.util,unittest
from pathlib import Path
from types import SimpleNamespace as NS
BUNDLE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/qwen_native_capture_candidate_v14')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
selection=module('qwen_v14_selection',BUNDLE/'selection.py');schema=module('qwen_v14_schema',BUNDLE/'qwen_mtp_gdn_schema_v8.py')
class Tensor:
    next_pointer=1
    def __init__(self,shape,dtype='BF16',values=None):self.shape=tuple(shape);self.dtype=dtype;self.values=values;self.device='SYMBOLIC_METADATA_ONLY';self.pointer=Tensor.next_pointer;Tensor.next_pointer+=1
    def data_ptr(self):return self.pointer
    def detach(self):return self
    def clone(self):return Tensor(self.shape,self.dtype,self.values)
    def cpu(self):return self
    def tolist(self):return self.values
    def stride(self):
        stride=[];n=1
        for s in reversed(self.shape):stride.append(n);n*=s
        return tuple(reversed(stride))
    def __getitem__(self,s):
        if isinstance(s,tuple):
            shape=list(self.shape)
            for i,x in enumerate(s):
                if isinstance(x,slice):shape[i]=len(range(*x.indices(shape[i])))
            return Tensor(shape,self.dtype)
        return Tensor((len(range(*s.indices(self.shape[0]))),)+self.shape[1:],self.dtype)
    def index_select(self,dim,indices):return Tensor((len(indices.values),)+self.shape[1:],self.dtype)
TORCH=NS(float16='FP16',bfloat16='torch.bfloat16',float32='torch.float32',float8_e4m3fn='FP8',int64='I64',cuda=NS(is_current_stream_capturing=lambda:False),tensor=lambda values,**kwargs:Tensor((len(values),),'I64',values))
def metadata(starts,slots,accepted,total):return NS(spec_sequence_masks=True,num_spec_decodes=len(accepted),num_actual_tokens=total,spec_query_start_loc=Tensor((len(starts),),'I32',starts),spec_state_indices_tensor=Tensor((len(slots),5),'I32',slots),num_accepted_tokens=Tensor((len(accepted),),'I32',accepted))
def extract(name,namespace):
    tree=ast.parse((BUNDLE/'worker.py').read_text());load=next(x for x in next(x for x in tree.body if isinstance(x,ast.ClassDef)).body if isinstance(x,ast.FunctionDef) and x.name=='load_model');fn=next(x for x in ast.walk(load) if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(BUNDLE/'worker.py'),'exec'),namespace);return namespace[name]
def gdn_fixture(armed):
    layer=NS(kv_cache=[None,Tensor((32,48,128,128),TORCH.float32)],norm=NS(activation='silu',weight=Tensor((128,),TORCH.bfloat16)),dt_bias=Tensor((48,),TORCH.bfloat16),A_log=Tensor((48,),TORCH.float32),head_k_dim=128,layer_norm_epsilon=1e-6)
    state=NS(gdn_armed=armed,gdn_snapshot=None,capture_seed=42);calls=[]
    def original(*args):calls.append(args);return 'ORIGINAL_RESULT'
    ns=dict(self=state,layer=layer,original=original,name='language_model.model.layers.0.linear_attn',torch=TORCH,select_request=selection.select_request,validate_tensor_metadata=schema.validate_tensor_metadata)
    return state,calls,extract('observe',ns)
def gdn_args(meta):return [Tensor((meta.num_actual_tokens,10240),TORCH.bfloat16),Tensor((meta.num_actual_tokens,48),TORCH.bfloat16),Tensor((meta.num_actual_tokens,48),TORCH.bfloat16),Tensor((meta.num_actual_tokens,48,128),TORCH.bfloat16),Tensor((meta.num_actual_tokens,48,128),TORCH.bfloat16),meta]
class WrapperReview(unittest.TestCase):
    def test_unarmed_and_duplicate_slot_delegation_exactly_once(self):
        for armed,slots in ((False,[1,2,3,4,5]),(True,[1,1,1,1,1])):
            state,calls,fn=gdn_fixture(armed);args=gdn_args(metadata([0,5],[slots],[1],5));self.assertEqual(fn(*args),'ORIGINAL_RESULT');self.assertEqual(calls,[tuple(args)]);self.assertIsNone(state.gdn_snapshot)
    def test_selected_subrequest_native_delegation_preserves_shapes(self):
        state,calls,fn=gdn_fixture(True);args=gdn_args(metadata([0,5,10],[[1,2,3,4,5],[6,7,8,9,10]],[2,1],10));self.assertEqual(fn(*args),'ORIGINAL_RESULT');self.assertEqual(len(calls),1)
        self.assertEqual(state.gdn_snapshot['plan']['query_tokens'],5);self.assertTrue(state.gdn_snapshot['native_operation_completed']);self.assertTrue(state.gdn_snapshot['validated_tensor_metadata']);self.assertEqual(state.gdn_snapshot['tensors']['before_state'].shape,(5,48,128,128))
    def test_FP8_and_GDN_captures_are_independent_not_aligned_model_step(self):
        state,calls,fn=gdn_fixture(True);fn(*gdn_args(metadata([0,5,10],[[1,2,3,4,5],[6,7,8,9,10]],[2,1],10)))
        state.capture_seed=43;state.fp8_armed=True;state.fp8_snapshot=None;w=Tensor((5120,17408),'FP8');state.fp8_target=NS(weight=w);state.fp8_gdn=NS(prefix='gdn');native_result=Tensor((5,5120),TORCH.bfloat16);fp8_calls=[]
        def original_fp8(*args):fp8_calls.append(args);return native_result
        ctx=NS(attn_metadata={'gdn':metadata([0,5],[[11,12,13,14,15]],[1],5)})
        observe=extract('observe_fp8',dict(self=state,torch=TORCH,original_fp8=original_fp8,get_forward_context=lambda:ctx,select_request=selection.select_request))
        got=observe(Tensor((5,17408),'FP8'),w,Tensor((5,136),TORCH.float32),Tensor((40,136),TORCH.float32),[128,128],TORCH.bfloat16)
        self.assertIs(got,native_result);self.assertEqual(len(fp8_calls),1);self.assertEqual(state.gdn_snapshot['capture_seed'],42);self.assertEqual(state.fp8_snapshot['capture_seed'],43)
        self.assertNotEqual(state.gdn_snapshot['plan']['original_state_slots'],state.fp8_snapshot['plan']['original_state_slots'])
if __name__=='__main__':unittest.main()

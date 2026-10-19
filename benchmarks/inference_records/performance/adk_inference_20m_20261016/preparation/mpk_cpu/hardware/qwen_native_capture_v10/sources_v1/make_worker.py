"""Versioned passive native worker; no imports of worker/Torch on CPU."""
from pathlib import Path
import hashlib
HERE=Path(__file__).parent
BASE=HERE.parents[1]/'qwen/device_v8_gdn_registration/worker_v8.py'
EXPECTED='72772a10a17fd01fa2766c8aa80c9b52855c4a494418178c7cd96e84b6eb95a6'
def build():
 if hashlib.sha256(BASE.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Sealed corrected observer changed')
 s=BASE.read_text().replace('from qwen_mtp_gdn_schema_v8 import select_request,validate_tensor_metadata','from qwen_mtp_gdn_schema_v8 import validate_tensor_metadata\nfrom selection import select_request')
 s=s.replace("('language_model.model.layers.0.linear_attn','language_model.model.layers.36.linear_attn')","('language_model.model.layers.0.linear_attn',)")
 s=s.replace("if layer.kv_cache[1].dtype!=torch.float32 or layer.norm.activation!='silu':","if layer.kv_cache[1].dtype!=torch.float32 or layer.norm.activation!='silu' or layer.dt_bias.dtype!=torch.bfloat16 or layer.norm.weight.dtype!=torch.bfloat16:")
 old_plan="""plan=select_request(attn_metadata.spec_query_start_loc.cpu().tolist(),attn_metadata.spec_state_indices_tensor.cpu().tolist(),
                    attn_metadata.num_accepted_tokens.cpu().tolist(),actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes)"""
 new_plan="""native_starts=attn_metadata.spec_query_start_loc.cpu().tolist();native_slots=attn_metadata.spec_state_indices_tensor.cpu().tolist();native_accepted=attn_metadata.num_accepted_tokens.cpu().tolist()
                plan=select_request(native_starts,native_slots,native_accepted,actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes)"""
 assert s.count(old_plan)==1;s=s.replace(old_plan,new_plan)
 s=s.replace('native_operation_completed=False)',"native_operation_completed=False,native_control_metadata=dict(query_start_loc=native_starts,state_indices=native_slots,num_accepted_tokens=native_accepted,num_actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes))")
 s=s.replace('native_operation_completed=False,native_control_metadata=', 'native_operation_completed=False,capture_seed=self.capture_seed,native_control_metadata=')
 anchor='        self.gdn_snapshot=None;self.gdn_armed=False;self.gdn_targets=[]'
 setup='''        self.capture_seed=None;self.fp8_snapshot=None;self.fp8_armed=False
        modules=dict(self.get_model().named_modules())
        self.fp8_target=modules.get('language_model.model.layers.0.mlp.down_proj')
        self.fp8_gdn=modules.get('language_model.model.layers.0.linear_attn')
        from vllm.model_executor.layers.quantization.utils import fp8_utils
        from vllm.forward_context import get_forward_context
        original_fp8=fp8_utils.w8a8_triton_block_scaled_mm
        def observe_fp8(a,w,sa,sw,block_size,output_dtype=torch.float16):
            result=original_fp8(a,w,sa,sw,block_size,output_dtype)
            if not self.fp8_armed or self.fp8_snapshot is not None or self.fp8_target is None:return result
            if w.data_ptr()!=self.fp8_target.weight.data_ptr() or tuple(a.shape)!=(5,17408):return result
            metadata=get_forward_context().attn_metadata[self.fp8_gdn.prefix]
            if metadata.spec_sequence_masks is None or metadata.num_spec_decodes<=0 or metadata.num_actual_tokens!=5:return result
            plan=select_request(metadata.spec_query_start_loc.cpu().tolist(),metadata.spec_state_indices_tensor.cpu().tolist(),metadata.num_accepted_tokens.cpu().tolist(),actual_tokens=5,num_spec_decodes=metadata.num_spec_decodes)
            if plan is None:return result
            if (a.dtype!=torch.float8_e4m3fn or w.dtype!=torch.float8_e4m3fn or sa.dtype!=torch.float32 or sw.dtype!=torch.float32 or tuple(w.shape)!=(5120,17408) or tuple(sa.shape)!=(5,136) or tuple(sw.shape)!=(40,136) or block_size!=[128,128] or output_dtype!=torch.bfloat16 or result.dtype!=torch.bfloat16):raise ValueError('Original native FP8 down M5 ABI changed')
            self.fp8_snapshot=dict(layer='language_model.model.layers.0.mlp.down_proj',capture_seed=self.capture_seed,plan=plan,original_block_size=list(block_size),native_full_shape=list(result.shape),
                tensors=dict(a=a.detach().clone(),a_scale=sa.detach().clone(),weight=w[:64].detach().clone(),weight_scale=sw[:1].detach().clone(),native_output=result[:,:64].detach().clone()),
                scope='Actual original quantized post-activation down projection; first64 output columns; no candidate math, quantizer or return-buffer replacement')
            self.fp8_armed=False
            return result
        fp8_utils.w8a8_triton_block_scaled_mm=observe_fp8
'''
 assert s.count(anchor)==1;s=s.replace(anchor,anchor+'\n'+setup)
 s+= (HERE/'worker_extra.txt').read_text();(HERE/'worker.py').write_text(s)
 return hashlib.sha256(s.encode()).hexdigest()
if __name__=='__main__':print(build())

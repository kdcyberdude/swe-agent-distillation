"""Unadmitted native MTP5 GDN observer; no acting inputs or policy changes.

Import only inside a separately admitted native-model GPU diagnostic. It wraps
one existing opaque native post-conv call and delegates original computation.
"""
import hashlib
import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker

from qwen_mtp_gdn_schema_v8 import select_request,validate_tensor_metadata


class NativeMTPGDNObserver(Worker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.gdn_snapshot=None;self.gdn_armed=False;self.gdn_targets=[]
        for name,layer in self.get_model().named_modules():
            if name not in ('language_model.model.layers.0.linear_attn','language_model.model.layers.36.linear_attn'):continue
            self.gdn_targets.append(name)
            original=layer._forward_core_decode_spec_post_conv_fused_norm
            def observe(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata,*,layer=layer,original=original,name=name):
                if not self.gdn_armed or self.gdn_snapshot is not None:
                    return original(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata)
                if torch.cuda.is_current_stream_capturing():raise ValueError('Never copy diagnostics inside native CUDA graph')
                if attn_metadata.spec_sequence_masks is None or attn_metadata.num_spec_decodes<=0:
                    raise ValueError('Observer only attaches to actual trained-MTP speculative decode')
                plan=select_request(attn_metadata.spec_query_start_loc.cpu().tolist(),attn_metadata.spec_state_indices_tensor.cpu().tolist(),
                    attn_metadata.num_accepted_tokens.cpu().tolist(),actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes)
                if plan is None:return original(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata)
                if layer.kv_cache[1].dtype!=torch.float32 or layer.norm.activation!='silu':
                    raise ValueError('Preserve original FP32 recurrent state and native SiLU gate')
                first,last=plan['first'],plan['last'];indices=torch.tensor(plan['selected_unique_state_slots'],dtype=torch.int64,device=layer.kv_cache[1].device)
                tensors={key:value[first:last].detach().clone() for key,value in dict(mixed_qkv=mixed_qkv,a=a,b=b,output_gate=output_gate).items()}
                tensors.update(A_log=layer.A_log.detach().clone(),dt_bias=layer.dt_bias.detach().clone(),norm_weight=layer.norm.weight.detach().clone(),
                    before_state=layer.kv_cache[1].index_select(0,indices).clone())
                original_strides={key:list(value.stride()) for key,value in dict(mixed_qkv=mixed_qkv,a=a,b=b,output_gate=output_gate,state=layer.kv_cache[1]).items()}
                self.gdn_snapshot=dict(layer=name,plan=plan,tensors=tensors,original_strides=original_strides,
                    scale=layer.head_k_dim**-.5,norm_eps=layer.layer_norm_epsilon,gate_activation=layer.norm.activation,
                    native_operation_completed=False)
                # Exactly one original opaque CUDA operation; no replacement math.
                try:result=original(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata)
                except BaseException as error:
                    self.gdn_armed=False;self.gdn_snapshot['failure']=repr(error)
                    raise
                tensors.update(native_output=core_attn_out[first:last].detach().clone(),after_state=layer.kv_cache[1].index_select(0,indices).clone())
                metadata={key:dict(shape=list(value.shape),dtype=str(value.dtype),retained_stride=list(value.stride())) for key,value in tensors.items()}
                self.gdn_snapshot.update(metadata=metadata,native_operation_completed=True,validated_tensor_metadata=False)
                validate_tensor_metadata(metadata)
                self.gdn_snapshot['validated_tensor_metadata']=True
                self.gdn_armed=False
                return result
            layer._forward_core_decode_spec_post_conv_fused_norm=observe

    def native_gdn_mtp_arm(self):
        config=self.vllm_config;spec=config.speculative_config
        if (not self.model_config.enforce_eager or self.model_config.dtype!=torch.bfloat16 or
                self.model_config.quantization!='fp8' or self.cache_config.cache_dtype!='auto' or
                self.model_config.max_model_len!=32768 or self.model_config.seed!=42 or
                spec is None or spec.method!='mtp' or spec.num_speculative_tokens!=4 or
                self.cache_config.enable_prefix_caching or self.parallel_config.tensor_parallel_size!=1 or self.parallel_config.pipeline_parallel_size!=6):
            raise ValueError('Keep exact native eager32K/engine42/APCoff/TP1PP6/BF16/MTP4 policy')
        text=self.model_config.hf_text_config
        if (text.hidden_size,text.num_hidden_layers,text.linear_num_key_heads,text.linear_num_value_heads)!=(5120,64,16,48):
            raise ValueError('Require original Qwen3.8-27B hybrid checkpoint architecture')
        if self.gdn_snapshot is not None:raise ValueError('Preserve existing native GDN capture')
        self.gdn_armed=bool(self.gdn_targets)
        return dict(armed=self.gdn_armed,targets=self.gdn_targets,scope='Post-conv actual five-token speculative query only; template xhigh and full natural42/43 policy must independently be bound by controller.')

    def native_gdn_mtp_take(self,directory):
        self.gdn_armed=False
        if not self.gdn_targets:return dict(skipped=True)
        if self.gdn_snapshot is None:raise ValueError('No actual MTP5 post-conv call captured')
        uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        folder=Path(directory)/('GPU-'+uuid.removeprefix('GPU-'));folder.mkdir(parents=True,exist_ok=False)
        tensors={k:v.detach().cpu() for k,v in self.gdn_snapshot['tensors'].items()};path=folder/'actual_postconv_MTP5.pt';torch.save(tensors,path)
        report={k:v for k,v in self.gdn_snapshot.items() if k!='tensors'}
        report.update(uuid=uuid,file=path.name,file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            tensor_sha256={k:hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,v in tensors.items()},
            model_dtype=str(self.model_config.dtype),quantization=self.model_config.quantization,
            original_scope='Actual existing native MTP5 post-conv mixed_qkv/a/b/gate plus original constants, selected FP32 recurrent slots before/after, native output and actual accepted-count/slot metadata. No prefill/preconv substitution, no candidate operation, no precision/template/cap/seed change. Native exactresponse reproduction/control and image/source bindings required before interpreting this diagnostic.')
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        return dict(uuid=uuid,skipped=False,report=str(folder/'report.json'),bytes=path.stat().st_size)

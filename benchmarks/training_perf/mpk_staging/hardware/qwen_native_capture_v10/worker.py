"""Unadmitted native MTP5 GDN observer; no acting inputs or policy changes.

Import only inside a separately admitted native-model GPU diagnostic. It wraps
one existing opaque native post-conv call and delegates original computation.
"""
import hashlib
import json
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker

from qwen_mtp_gdn_schema_v8 import validate_tensor_metadata
from selection import select_request


class NativeMTPGDNObserver(Worker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.gdn_snapshot=None;self.gdn_armed=False;self.gdn_targets=[]
        self.capture_seed=None;self.fp8_snapshot=None;self.fp8_armed=False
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

        for name,layer in self.get_model().named_modules():
            if name not in ('language_model.model.layers.0.linear_attn',):continue
            self.gdn_targets.append(name)
            original=layer._forward_core_decode_spec_post_conv_fused_norm
            def observe(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata,*,layer=layer,original=original,name=name):
                if not self.gdn_armed or self.gdn_snapshot is not None:
                    return original(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata)
                if torch.cuda.is_current_stream_capturing():raise ValueError('Never copy diagnostics inside native CUDA graph')
                if attn_metadata.spec_sequence_masks is None or attn_metadata.num_spec_decodes<=0:
                    raise ValueError('Observer only attaches to actual trained-MTP speculative decode')
                native_starts=attn_metadata.spec_query_start_loc.cpu().tolist();native_slots=attn_metadata.spec_state_indices_tensor.cpu().tolist();native_accepted=attn_metadata.num_accepted_tokens.cpu().tolist()
                plan=select_request(native_starts,native_slots,native_accepted,actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes)
                if plan is None:return original(mixed_qkv,b,a,output_gate,core_attn_out,attn_metadata)
                if layer.kv_cache[1].dtype!=torch.float32 or layer.norm.activation!='silu' or layer.dt_bias.dtype!=torch.bfloat16 or layer.norm.weight.dtype!=torch.bfloat16:
                    raise ValueError('Preserve original FP32 recurrent state and native SiLU gate')
                first,last=plan['first'],plan['last'];indices=torch.tensor(plan['selected_unique_state_slots'],dtype=torch.int64,device=layer.kv_cache[1].device)
                tensors={key:value[first:last].detach().clone() for key,value in dict(mixed_qkv=mixed_qkv,a=a,b=b,output_gate=output_gate).items()}
                tensors.update(A_log=layer.A_log.detach().clone(),dt_bias=layer.dt_bias.detach().clone(),norm_weight=layer.norm.weight.detach().clone(),
                    before_state=layer.kv_cache[1].index_select(0,indices).clone())
                original_strides={key:list(value.stride()) for key,value in dict(mixed_qkv=mixed_qkv,a=a,b=b,output_gate=output_gate,state=layer.kv_cache[1]).items()}
                self.gdn_snapshot=dict(layer=name,plan=plan,tensors=tensors,original_strides=original_strides,
                    scale=layer.head_k_dim**-.5,norm_eps=layer.layer_norm_epsilon,gate_activation=layer.norm.activation,
                    native_operation_completed=False,capture_seed=self.capture_seed,native_control_metadata=dict(query_start_loc=native_starts,state_indices=native_slots,num_accepted_tokens=native_accepted,num_actual_tokens=attn_metadata.num_actual_tokens,num_spec_decodes=attn_metadata.num_spec_decodes))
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

    def native_capture_identity(self):
        import inspect
        from vllm.model_executor.layers.quantization.utils import fp8_utils
        from vllm import _custom_ops
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
        native_paths={'fp8_utils':Path(fp8_utils.__file__),'custom_ops':Path(_custom_ops.__file__),'gdn':Path(qwen_gdn_linear_attn.__file__)}
        prop=torch.cuda.get_device_properties(torch.cuda.current_device())
        return dict(uuid='GPU-'+str(prop.uuid).removeprefix('GPU-'),rank=self.parallel_config.rank,arch=prop.major*10+prop.minor,
            hidden=self.model_config.hf_text_config.hidden_size,model_dtype=str(self.model_config.dtype),
            quantization=self.model_config.quantization,ssm_dtype=self.cache_config.mamba_ssm_cache_dtype,
            kv_dtype=self.cache_config.cache_dtype,targets=self.gdn_targets,
            native_source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in native_paths.items()},
            native_GDN_signature=str(inspect.signature(_custom_ops.fused_gdn_decode_post_conv_mtp)),
            observer='native_postconv_S6_M5_v10',selected_layer='language_model.model.layers.0.linear_attn')

    def native_capture_phase(self,seed):
        if seed not in (42,43):raise ValueError('Preserve both original sampling seeds')
        self.capture_seed=seed
        return dict(rank=self.parallel_config.rank,seed=seed)

    def native_capture_arm(self):
        result=self.native_gdn_mtp_arm()
        self.fp8_armed=self.fp8_target is not None
        return result

    def native_capture_finish(self,directory):
        gdn=self.native_gdn_mtp_take(str(Path(directory)/'gdn'))
        if not gdn.get('skipped'):
            report_path=Path(gdn['report']);report=json.loads(report_path.read_text());cpu=torch.load(report_path.parent/report['file'],map_location='cpu',weights_only=True)
            if not all(bool(torch.isfinite(v.float()).all()) for v in cpu.values()):raise ValueError('Actual native GDN tensors must be finite')
            report['all_tensors_finite_CPU']=True;report_path.write_text(json.dumps(report,indent=2)+'\n')
        self.fp8_armed=False
        identity=self.native_capture_identity();result=dict(**identity,gdn=gdn,fp8={'skipped':True})
        if self.fp8_target is not None:
            if self.fp8_snapshot is None:raise ValueError('No actual native down-projection M5 speculative call captured')
            folder=Path(directory)/'fp8'/identity['uuid'];folder.mkdir(parents=True,exist_ok=False)
            tensors={k:v.detach().cpu().contiguous() for k,v in self.fp8_snapshot['tensors'].items()}
            path=folder/'actual_down_M5.pt';torch.save(tensors,path)
            if not all(bool(torch.isfinite(v.float()).all()) for v in tensors.values()):raise ValueError('Actual native FP8 tensors must be finite')
            if not bool((tensors['a_scale']>0).all()) or not bool((tensors['weight_scale']>0).all()):raise ValueError('Original FP8 block scales must remain positive')
            represented=tensors['a'].float().double()*tensors['a_scale'].double().repeat_interleave(128,dim=1)
            weights=tensors['weight'].float().double()*tensors['weight_scale'].double().repeat_interleave(128,dim=1)
            reference=represented@weights.t();delta=tensors['native_output'].double()-reference
            relative=float(delta.norm()/reference.norm().clamp_min(1e-30));maximum=float(delta.abs().max()/reference.square().mean().sqrt().clamp_min(1e-30))
            torch.save(dict(reference=reference),folder/'native_FP64_reference.pt')
            report={k:v for k,v in self.fp8_snapshot.items() if k!='tensors'}
            report['native_FP64']={'relative_l2':relative,'max_error_over_reference_rms':maximum,'passed':relative<=.01 and maximum<=.1,'scope':'FullK17408 actual native first64 columns; CPU FP64 represented operands, no candidate operation'}
            report.update(uuid=identity['uuid'],file=path.name,file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                metadata={k:dict(shape=list(v.shape),dtype=str(v.dtype),stride=list(v.stride())) for k,v in tensors.items()},
                tensor_sha256={k:hashlib.sha256(v.view(torch.uint8).numpy().tobytes()).hexdigest() for k,v in tensors.items()})
            (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            if not report['native_FP64']['passed']:raise ValueError('Original native FP8 unchanged FP64 gate failed')
            result['fp8']=dict(skipped=False,report=str(folder/'report.json'))
        return result

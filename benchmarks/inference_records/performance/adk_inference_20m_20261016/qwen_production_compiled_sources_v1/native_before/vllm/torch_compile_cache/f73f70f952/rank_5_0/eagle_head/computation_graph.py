from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s47)", L_input_ids_: "i32[s47]", L_self_modules_model_modules_embed_tokens_parameters_weight_: "bf16[248320, 5120]", s47: "Sym(s47)", L_hidden_states_: "bf16[s47, 5120]", L_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_: "bf16[5120]", L_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_: "bf16[5120]", L_self_modules_model_modules_fc_parameters_weight_: "bf16[5120, 10240]", L_positions_: "i64[s47]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f8e4m3fn[14336, 5120]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_: "f32[112, 40]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[256]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[256]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[1048576, 64]", SYNTHETIC_LOCAL_tmp_0_ : vllm_utils_torch_utils_LayerName, L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f8e4m3fn[5120, 6144]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_: "f32[40, 48]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f8e4m3fn[34816, 5120]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_: "f32[272, 40]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f8e4m3fn[5120, 17408]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_: "f32[40, 136]", L_self_modules_model_modules_norm_parameters_weight_: "bf16[5120]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_model_modules_embed_tokens_parameters_weight_ = L_self_modules_model_modules_embed_tokens_parameters_weight_
        l_hidden_states_ = L_hidden_states_
        l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_ = L_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_
        l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_ = L_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_
        l_self_modules_model_modules_fc_parameters_weight_ = L_self_modules_model_modules_fc_parameters_weight_
        l_positions_ = L_positions_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        synthetic_local_tmp_0_ = SYNTHETIC_LOCAL_tmp_0_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_
        l_self_modules_model_modules_norm_parameters_weight_ = L_self_modules_model_modules_norm_parameters_weight_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_model_modules_embed_tokens_parameters_weight_, l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_, l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_, l_hidden_states_, l_self_modules_model_modules_fc_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, s47, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_, l_positions_);  l_input_ids_ = l_self_modules_model_modules_embed_tokens_parameters_weight_ = l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_ = l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_ = l_hidden_states_ = l_self_modules_model_modules_fc_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = l_positions_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        getitem_5 = submod_0[5];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, synthetic_local_tmp_0_, getitem_2, getitem_3);  getitem = getitem_1 = synthetic_local_tmp_0_ = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, getitem_4, s47, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_, l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, getitem_5, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_, l_self_modules_model_modules_norm_parameters_weight_);  getitem_3 = s72 = getitem_4 = s47 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_ = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = getitem_5 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_ = l_self_modules_model_modules_norm_parameters_weight_ = None
        getitem_6 = submod_2[0];  submod_2 = None
        return (getitem_6,)

    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s47]", s72: "Sym(s47)", l_self_modules_model_modules_embed_tokens_parameters_weight_: "bf16[248320, 5120]", l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_: "bf16[5120]", l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_: "bf16[5120]", l_hidden_states_: "bf16[s47, 5120]", l_self_modules_model_modules_fc_parameters_weight_: "bf16[5120, 10240]", l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[5120]", s47: "Sym(s47)", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f8e4m3fn[14336, 5120]", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_: "f32[112, 40]", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_: "bf16[256]", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_: "bf16[256]", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[1048576, 64]", l_positions_: "i64[s47]"):
            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:512 in forward, code: return self.quant_method.embedding(self, input_.long())
            long: "i64[s47]" = l_input_ids_.long();  l_input_ids_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:85 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s47, 5120]" = torch.nn.functional.embedding(long, l_self_modules_model_modules_embed_tokens_parameters_weight_);  long = l_self_modules_model_modules_embed_tokens_parameters_weight_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py:157 in forward_native, code: weight = self.weight.float() + 1.0
            float_1: "f32[5120]" = l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_.float();  l_self_modules_model_modules_pre_fc_norm_embedding_parameters_weight_ = None
            add: "f32[5120]" = float_1 + 1.0;  float_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default: "bf16[s47, 5120]" = torch.ops.vllm_ir.rms_norm.default(embedding, add, 1e-06);  embedding = add = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py:157 in forward_native, code: weight = self.weight.float() + 1.0
            float_2: "f32[5120]" = l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_.float();  l_self_modules_model_modules_pre_fc_norm_hidden_parameters_weight_ = None
            add_1: "f32[5120]" = float_2 + 1.0;  float_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_1: "bf16[s47, 5120]" = torch.ops.vllm_ir.rms_norm.default(l_hidden_states_, add_1, 1e-06);  l_hidden_states_ = add_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_5_mtp.py:164 in forward, code: hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            cat: "bf16[s47, 10240]" = torch.cat([rms_norm_default, rms_norm_default_1], dim = -1);  rms_norm_default = rms_norm_default_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
            linear: "bf16[s47, 5120]" = torch._C._nn.linear(cat, l_self_modules_model_modules_fc_parameters_weight_, None);  cat = l_self_modules_model_modules_fc_parameters_weight_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py:157 in forward_native, code: weight = self.weight.float() + 1.0
            float_3: "f32[5120]" = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
            add_2: "f32[5120]" = float_3 + 1.0;  float_3 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            rms_norm_default_2: "bf16[s47, 5120]" = torch.ops.vllm_ir.rms_norm.default(linear, add_2, 1e-06);  add_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:116 in apply_weights, code: input_2d = x.view(-1, x.shape[-1])
            view: "bf16[s47, 5120]" = rms_norm_default_2.view(-1, 5120);  rms_norm_default_2 = None

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s47)" = torch.ops.aten.sym_size.int(view, 0)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:594 in per_token_group_quant_fp8, code: x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
            empty: "f8e4m3fn[s47, 5120]" = torch.empty(sym_size_int, 5120, device = device(type='cuda', index=5), dtype = torch.float8_e4m3fn);  sym_size_int = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:618 in per_token_group_quant_fp8, code: x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
            size = torch.Size([s47, 40])
            empty_1: "f32[s47, 40]" = torch.empty(size, device = device(type='cuda', index=5), dtype = torch.float32);  size = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:625 in per_token_group_quant_fp8, code: torch.ops._C.per_token_group_fp8_quant(
            per_token_group_fp8_quant = torch.ops._C.per_token_group_fp8_quant(view, empty, empty_1, 128, 1e-10, -448.0, 448.0, False, False, False);  view = per_token_group_fp8_quant = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/triton.py:173 in apply_block_scaled_mm, code: return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
            w8a8_triton_block_scaled_mm_func: "bf16[s47, 14336]" = torch.ops.vllm.w8a8_triton_block_scaled_mm_func(empty, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, empty_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_, [128, 128], torch.bfloat16);  empty = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = empty_1 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_scale_inv_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:141 in apply_weights, code: return output.to(dtype=out_dtype).view(*output_shape)
            to: "bf16[s47, 14336]" = w8a8_triton_block_scaled_mm_func.to(dtype = torch.bfloat16);  w8a8_triton_block_scaled_mm_func = None
            view_1: "bf16[s47, 14336]" = to.view(s47, 14336);  to = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_next.py:398 in _project_qkv_gate, code: q_gate, k, v = qkv.split(
            split = view_1.split([12288, 1024, 1024], dim = -1);  view_1 = None
            getitem: "bf16[s47, 12288]" = split[0]
            getitem_1: "bf16[s47, 1024]" = split[1]
            getitem_2: "bf16[s47, 1024]" = split[2];  split = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:227 in fused_qk_rmsnorm_rope_gate, code: q_out = torch.empty(
            empty_2: "bf16[s47, 6144]" = torch.empty((s47, 6144), dtype = torch.bfloat16, device = device(type='cuda', index=5))

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:230 in fused_qk_rmsnorm_rope_gate, code: k_out = torch.empty(
            empty_3: "bf16[s47, 1024]" = torch.empty((s47, 1024), dtype = torch.bfloat16, device = device(type='cuda', index=5))

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:233 in fused_qk_rmsnorm_rope_gate, code: gate_out = torch.empty_like(q_out)
            empty_like: "bf16[s47, 6144]" = torch.empty_like(empty_2)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:243 in fused_qk_rmsnorm_rope_gate, code: _fused_qk_rmsnorm_rope_gate_kernel[grid](
            triton_kernel_wrapper_mutation = torch.ops.higher_order.triton_kernel_wrapper_mutation(kernel_idx = 4, constant_args_idx = 3, grid = [(s47, 28, 1)], tma_descriptor_metadata = {}, kwargs = {'q_gate_ptr': getitem, 'k_ptr': getitem_1, 'q_out_ptr': empty_2, 'k_out_ptr': empty_3, 'gate_out_ptr': empty_like, 'q_weight_ptr': l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_, 'k_weight_ptr': l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_, 'cos_sin_cache_ptr': l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_, 'positions_ptr': l_positions_});  getitem = getitem_1 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_norm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = l_positions_ = triton_kernel_wrapper_mutation = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:526 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size_1 = torch.Size([s47, 6144]);  s47 = None
            empty_4: "bf16[s47, 6144]" = torch.empty(size_1, dtype = torch.bfloat16, device = device(type='cuda', index=5));  size_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:531 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s47, 24, 256]" = empty_2.view(-1, 24, 256);  empty_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:532 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_3: "bf16[s47, 24, 256]" = empty_4.view(-1, 24, 256);  empty_4 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:534 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s47, 4, 256]" = empty_3.view(-1, 4, 256);  empty_3 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:536 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_5: "bf16[s47, 4, 256]" = getitem_2.view(-1, 4, 256);  getitem_2 = None
            return (view_4, view_5, view_2, view_3, empty_like, linear)

    class submod_1(torch.nn.Module):
        def forward(self, key: "bf16[s47, 4, 256]", s72: "Sym(s47)", value: "bf16[s47, 4, 256]", synthetic_local_tmp_0_ : vllm_utils_torch_utils_LayerName, query: "bf16[s47, 24, 256]", output_2: "bf16[s47, 24, 256]"):
            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:566 in forward, code: kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            unified_kv_cache_update: "bf16[0]" = torch.ops.vllm.unified_kv_cache_update(key, value, synthetic_local_tmp_0_)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:569 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query, key, value, output_2, synthetic_local_tmp_0_, kv_cache_dummy_dep = unified_kv_cache_update);  query = key = value = output_2 = synthetic_local_tmp_0_ = unified_kv_cache_update = unified_attention_with_output = None
            return ()

    class submod_2(torch.nn.Module):
        def forward(self, output_2: "bf16[s47, 24, 256]", s72: "Sym(s47)", gate_out: "bf16[s47, 6144]", s47: "Sym(s47)", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f8e4m3fn[5120, 6144]", l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_: "f32[40, 48]", l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", output_parallel: "bf16[s47, 5120]", l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f8e4m3fn[34816, 5120]", l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_: "f32[272, 40]", l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f8e4m3fn[5120, 17408]", l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_: "f32[40, 136]", l_self_modules_model_modules_norm_parameters_weight_: "bf16[5120]"):
            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/attention.py:577 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s47, 6144]" = output_2.view(-1, 6144);  output_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_next.py:457 in forward, code: attn_output = attn_output * torch.sigmoid(gate)
            sigmoid: "bf16[s47, 6144]" = torch.sigmoid(gate_out);  gate_out = None
            mul: "bf16[s47, 6144]" = view * sigmoid;  view = sigmoid = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:116 in apply_weights, code: input_2d = x.view(-1, x.shape[-1])
            view_1: "bf16[s47, 6144]" = mul.view(-1, 6144);  mul = None

            # No stacktrace found for following nodes
            sym_size_int: "Sym(s47)" = torch.ops.aten.sym_size.int(view_1, 0)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:594 in per_token_group_quant_fp8, code: x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
            empty: "f8e4m3fn[s47, 6144]" = torch.empty(sym_size_int, 6144, device = device(type='cuda', index=5), dtype = torch.float8_e4m3fn);  sym_size_int = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:618 in per_token_group_quant_fp8, code: x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
            size = torch.Size([s47, 48])
            empty_1: "f32[s47, 48]" = torch.empty(size, device = device(type='cuda', index=5), dtype = torch.float32);  size = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:625 in per_token_group_quant_fp8, code: torch.ops._C.per_token_group_fp8_quant(
            per_token_group_fp8_quant = torch.ops._C.per_token_group_fp8_quant(view_1, empty, empty_1, 128, 1e-10, -448.0, 448.0, False, False, False);  view_1 = per_token_group_fp8_quant = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/triton.py:173 in apply_block_scaled_mm, code: return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
            w8a8_triton_block_scaled_mm_func: "bf16[s47, 5120]" = torch.ops.vllm.w8a8_triton_block_scaled_mm_func(empty, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, empty_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_, [128, 128], torch.bfloat16);  empty = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = empty_1 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_scale_inv_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:141 in apply_weights, code: return output.to(dtype=out_dtype).view(*output_shape)
            to: "bf16[s47, 5120]" = w8a8_triton_block_scaled_mm_func.to(dtype = torch.bfloat16);  w8a8_triton_block_scaled_mm_func = None
            view_2: "bf16[s47, 5120]" = to.view(s47, 5120);  to = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py:157 in forward_native, code: weight = self.weight.float() + 1.0
            float_1: "f32[5120]" = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None
            add: "f32[5120]" = float_1 + 1.0;  float_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_default = torch.ops.vllm_ir.fused_add_rms_norm.default(view_2, output_parallel, add, 1e-06);  view_2 = output_parallel = add = None
            getitem: "bf16[s47, 5120]" = fused_add_rms_norm_default[0]
            getitem_1: "bf16[s47, 5120]" = fused_add_rms_norm_default[1];  fused_add_rms_norm_default = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:116 in apply_weights, code: input_2d = x.view(-1, x.shape[-1])
            view_3: "bf16[s47, 5120]" = getitem.view(-1, 5120);  getitem = None

            # No stacktrace found for following nodes
            sym_size_int_1: "Sym(s47)" = torch.ops.aten.sym_size.int(view_3, 0)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:594 in per_token_group_quant_fp8, code: x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
            empty_2: "f8e4m3fn[s47, 5120]" = torch.empty(sym_size_int_1, 5120, device = device(type='cuda', index=5), dtype = torch.float8_e4m3fn);  sym_size_int_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:618 in per_token_group_quant_fp8, code: x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
            size_1 = torch.Size([s47, 40])
            empty_3: "f32[s47, 40]" = torch.empty(size_1, device = device(type='cuda', index=5), dtype = torch.float32);  size_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:625 in per_token_group_quant_fp8, code: torch.ops._C.per_token_group_fp8_quant(
            per_token_group_fp8_quant_1 = torch.ops._C.per_token_group_fp8_quant(view_3, empty_2, empty_3, 128, 1e-10, -448.0, 448.0, False, False, False);  view_3 = per_token_group_fp8_quant_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/triton.py:173 in apply_block_scaled_mm, code: return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
            w8a8_triton_block_scaled_mm_func_1: "bf16[s47, 34816]" = torch.ops.vllm.w8a8_triton_block_scaled_mm_func(empty_2, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, empty_3, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_, [128, 128], torch.bfloat16);  empty_2 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = empty_3 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_scale_inv_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:141 in apply_weights, code: return output.to(dtype=out_dtype).view(*output_shape)
            to_1: "bf16[s47, 34816]" = w8a8_triton_block_scaled_mm_func_1.to(dtype = torch.bfloat16);  w8a8_triton_block_scaled_mm_func_1 = None
            view_4: "bf16[s47, 34816]" = to_1.view(s47, 34816);  to_1 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/activation.py:141 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem_2: "bf16[s47, 17408]" = view_4[(Ellipsis, slice(None, 17408, None))]
            silu: "bf16[s47, 17408]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
            getitem_3: "bf16[s47, 17408]" = view_4[(Ellipsis, slice(17408, None, None))];  view_4 = None
            mul_1: "bf16[s47, 17408]" = silu * getitem_3;  silu = getitem_3 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:116 in apply_weights, code: input_2d = x.view(-1, x.shape[-1])
            view_5: "bf16[s47, 17408]" = mul_1.view(-1, 17408);  mul_1 = None

            # No stacktrace found for following nodes
            sym_size_int_2: "Sym(s47)" = torch.ops.aten.sym_size.int(view_5, 0)

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:594 in per_token_group_quant_fp8, code: x_q = torch.empty(x.shape, device=x.device, dtype=dtype)
            empty_4: "f8e4m3fn[s47, 17408]" = torch.empty(sym_size_int_2, 17408, device = device(type='cuda', index=5), dtype = torch.float8_e4m3fn);  sym_size_int_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:618 in per_token_group_quant_fp8, code: x_s = torch.empty(shape, device=x.device, dtype=torch.float32)
            size_2 = torch.Size([s47, 136])
            empty_5: "f32[s47, 136]" = torch.empty(size_2, device = device(type='cuda', index=5), dtype = torch.float32);  size_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/fp8_utils.py:625 in per_token_group_quant_fp8, code: torch.ops._C.per_token_group_fp8_quant(
            per_token_group_fp8_quant_2 = torch.ops._C.per_token_group_fp8_quant(view_5, empty_4, empty_5, 128, 1e-10, -448.0, 448.0, False, False, False);  view_5 = per_token_group_fp8_quant_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/triton.py:173 in apply_block_scaled_mm, code: return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
            w8a8_triton_block_scaled_mm_func_2: "bf16[s47, 5120]" = torch.ops.vllm.w8a8_triton_block_scaled_mm_func(empty_4, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, empty_5, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_, [128, 128], torch.bfloat16);  empty_4 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = empty_5 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_scale_inv_ = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/scaled_mm/BlockScaledMMLinearKernel.py:141 in apply_weights, code: return output.to(dtype=out_dtype).view(*output_shape)
            to_2: "bf16[s47, 5120]" = w8a8_triton_block_scaled_mm_func_2.to(dtype = torch.bfloat16);  w8a8_triton_block_scaled_mm_func_2 = None
            view_6: "bf16[s47, 5120]" = to_2.view(s47, 5120);  to_2 = s47 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/layernorm.py:157 in forward_native, code: weight = self.weight.float() + 1.0
            float_2: "f32[5120]" = l_self_modules_model_modules_norm_parameters_weight_.float();  l_self_modules_model_modules_norm_parameters_weight_ = None
            add_1: "f32[5120]" = float_2 + 1.0;  float_2 = None

            # File: /usr/local/lib/python3.12/dist-packages/vllm/ir/op.py:372 in __call__, code: return self.torch_op(*args, **kwargs)
            fused_add_rms_norm_default_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(view_6, getitem_1, add_1, 1e-06);  view_6 = getitem_1 = add_1 = None
            getitem_4: "bf16[s47, 5120]" = fused_add_rms_norm_default_1[0];  fused_add_rms_norm_default_1 = None
            return (getitem_4,)

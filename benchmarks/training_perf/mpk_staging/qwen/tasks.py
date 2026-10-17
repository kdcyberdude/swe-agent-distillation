"""Versioned task requirements, not claims that MPK implements these tasks."""
import argparse
import hashlib
import json
from pathlib import Path


def contract(config, quality, policy):
    text = config['text_config']; quant = config['quantization_config']
    expected = ['linear_attention'] * 3 + ['full_attention']
    if (config['architectures'], text['layer_types']) != (['Qwen3_5ForConditionalGeneration'], expected * 16):
        raise ValueError('Require original 48 GDN / 16 full-attention Qwen architecture')
    keys = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=64, vocab_size=248320,
        linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        num_attention_heads=24, num_key_value_heads=4, head_dim=256)
    if any(text[k] != v for k, v in keys.items()):
        raise ValueError('Original checkpoint dimensions changed')
    engine = quality['engine_config']
    if (engine['speculative_config'], engine['mamba_ssm_cache_dtype'], engine['dtype'], engine['max_model_len']) != (
        dict(method='mtp', num_speculative_tokens=4), 'float32', 'bfloat16', 32768):
        raise ValueError('Preserve original MTP4 / FP32 recurrent / BF16 / 32K policy')
    if quant['weight_block_size'] != [128, 128] or quant['quant_method'] != 'fp8':
        raise ValueError('Require original block128 FP8 checkpoint representation')
    if (quant['fmt'], quant['activation_scheme']) != ('e4m3', 'dynamic'):
        raise ValueError('Require original E4M3 dynamic activation quantization')
    if 'mtp.fc' not in quant['modules_to_not_convert']:
        raise ValueError('Preserve original BF16 trained MTP fusion projection')
    if (policy['Qwen_seeds'], policy['MTP_k_Qwen'], policy['KV_dtype'], policy['Qwen_SSM_dtype']) != (
        [42,43], 4, 'bfloat16', 'float32'):
        raise ValueError('Preserve original sampled seeds and state precision')
    if policy['Qwen_sampling'] != dict(temperature=1., top_p=.95, top_k=20, presence_penalty=0.,
        repetition_penalty=1., max_tokens=8192, reasoning_effort='xhigh', enable_thinking=True, preserve_thinking=True):
        raise ValueError('Preserve complete original xhigh natural sampling policy')
    return dict(ABI='qwen-original-fp8-mtp4/v1', implementation_status='CPU contracts only; no MPK task registration or GPU execution',
        linear_layers=[i for i, kind in enumerate(text['layer_types']) if kind == 'linear_attention'],
        full_attention_layers=[i for i, kind in enumerate(text['layer_types']) if kind == 'full_attention'],
        state=dict(conv_shape_SD=[7,10240], conv_shape_DS=[10240,7], conv_dtype='bfloat16',
                   temporal_shape=[48,128,128], temporal_dtype='float32', speculative_columns=5,
                   note='Conv span=kernel4-1+MTP4; use actual native layout/strides, never assume SD when runtime selects DS.'),
        tasks=[
            dict(name='qwen.fp8_block128_projection.v1', inputs=['activation_E4M3','activation_scale_FP32','original_weight_E4M3','original_weight_scale_FP32'],
                 output='BF16', arithmetic='Each K128 dot FP32 accumulator, original activation and weight scales applied in native order, FP32 accumulation across K128, final BF16 store; no weight/scale conversion.',
                 registry_implemented=False),
            dict(name='qwen.gdn_conv_speculative.v1', inputs=['packed_qkv_BF16','original_conv_weight_BF16','conv_state_BF16','native_accepted_count','state_indices','query_start_loc'],
                 output='native SiLU convolution staging and BF16 state, including accepted-prefix restoration', registry_implemented=False),
            dict(name='qwen.gdn_recurrent_speculative.v1', inputs=['qkv_BF16','gate_and_beta_native_precision','FP32_temporal_state','spec_state_indices','native_accepted_count'],
                 output='native recurrent output and all accepted-prefix FP32 states; retain original Q/K normalization, softplus/exp/beta staging and head mapping', registry_implemented=False),
            dict(name='qwen.mtp_trained_layer.v1', inputs=['token_embedding_BF16','previous_hidden_BF16','positions','paged_MTP_KV','original_MTP_weights'],
                 output='shared trained full-attention MTP layer0, reused sequentially for4 proposals; original GemmaRMSNorm weight+1/cast staging for pre_fc embedding/hidden then concat[embedding,hidden], original BF16 fc, full decoder layer, final GemmaRMSNorm', registry_implemented=False),
            dict(name='qwen.hybrid_accept_restore.v1', inputs=['native_verifier_result','five_target_state_columns','conv_history','target_KV_slots','trained_MTP_KV_slots'],
                 output='retain anchor+accepted draft prefix; correction/bonus remains unconsumed; invalidate rejected suffix, reconcile native MTP slots', registry_implemented=False)],
        numerical_gates=dict(relative_l2_max=.01, max_absolute_over_reference_rms_max=.1,
            reference='FP64 on identical represented original activation/weight/scales; native BF16 bits and frozen output/logprob diagnostics remain separate'),
        preserved=dict(reasoning='xhigh', MTP=4, seeds=[42,43], natural_cap=8192, combined_context=32768,
            BF16_KV=True, FP32_recurrent=True, original_weight_and_scale_bytes=True),
        missing_runtime=['SM89/SM120 task registration and arithmetic implementation','actual trained-MTP KV/state slot reconciliation',
                         'persistent scheduler graph and state ownership','native target rejection sampler/RNG handoff','working generation and GPU execution trace'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--quality-spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); quality=json.loads(a.quality_spec.read_text()); policy=Path(quality['policy'])
    if hashlib.sha256(policy.read_bytes()).hexdigest()!=quality['policy_sha256']:raise ValueError('Frozen quality policy changed')
    result=contract(json.loads(a.config.read_text()),quality,json.loads(policy.read_text()))
    result['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.config,a.quality_spec,policy,Path(__file__)]}
    a.output.write_text(json.dumps(result,indent=2)+'\n')

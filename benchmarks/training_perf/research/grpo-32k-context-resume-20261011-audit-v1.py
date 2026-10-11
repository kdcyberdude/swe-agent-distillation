"""Default-off source/config-only 32K context and native KV arithmetic audit."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
NATIVE=HERE/'grpo31-original-K6-native-M2-prep-resume-20261011-capacity-v1.py'

def run():
    spec=importlib.util.spec_from_file_location('_native_integer_source',NATIVE)
    provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
    mod=provider.native();n=vars(mod)
    result=[]
    try:
        for model,tp,block,inflight in [('gemma-4-E2B-it',1,32,4096),('gemma-4-31b-it-qat-w4a16-ct',1,16,1024),('gemma-4-31b-it-qat-w4a16-ct',2,16,1024)]:
            path=ROOT/'models'/model/'config.json';assert path.stat().st_size<2**20
            config=json.loads(path.read_text())['text_config'];text=NS(**config)
            count=config['num_hidden_layers']-config['num_kv_shared_layers'];specs={};logical=0;full_only=0;rows=[]
            for i,kind in enumerate(config['layer_types'][:count]):
                layer=n['gemma4_layer_config'](text,i);heads=max(1,layer.num_key_value_heads//tp)
                cls=n['FullAttentionSpec'] if kind=='full_attention' else n['SlidingWindowSpec']
                kw=dict(block_size=block,num_kv_heads=heads,head_size=layer.head_dim,dtype='bfloat16')
                if kind=='sliding_attention':kw['sliding_window']=config['sliding_window']
                obj=cls(**kw);specs[f'model.layers.{i}.self_attn.attn']=obj
                bytes_token=2*2*heads*layer.head_dim
                held=32768 if kind=='full_attention' else config['sliding_window']
                logical+=bytes_token*held
                if kind=='full_attention':full_only+=bytes_token*32768
                rows.append({'layer':i,'kind':kind,'KV_heads_per_rank':heads,'head_dim':layer.head_dim,'bytes_per_token_per_rank':bytes_token})
            cfg=NS(model_config=NS(max_model_len=32768,hf_config=NS(model_type='gemma4')),max_in_flight_tokens=inflight,
                parallel_config=NS(decode_context_parallel_size=1),speculative_config=None,
                attention_config=NS(hisparse_config=None),cache_config=NS(get_resolved_kv_cache_layout=lambda:NS(is_block_outermost=True)))
            layouts={}
            for layout in ['uniform_page','block_outermost_packed']:
                groups=n['_get_kv_cache_groups_uniform_page_size'](n['unify_kv_cache_spec_page_size'](specs)) if layout=='uniform_page' else n['_get_packed_kv_cache_groups'](cfg,specs)
                bound=n['_max_memory_usage_bytes_from_groups'](cfg,groups);pool_block=n['_pool_bytes_per_block'](groups)
                layouts[layout]={'group_count':len(groups),'native_bound_per_request_per_rank':bound,'pool_block_bytes':pool_block,
                    'M1_M2_M6_bounds':{str(m):m*bound for m in (1,2,6)}}
            result.append({'model':model,'TP':tp,'context_total':32768,'block_assumption':block,'in_flight_tokens':inflight,
                'independent_KV_layers':count,'shared_KV_alias_layers':config['num_kv_shared_layers'],'layer_specs':rows,
                'logical_steady_KV_bytes_per_request_per_rank':logical,'full_attention_only_bytes_per_request_per_rank':full_only,
                'hybrid_disabled_unpadded_bytes_per_request_per_rank':sum(row['bytes_per_token_per_rank']*32768 for row in rows),
                'native_layout_cases':layouts,'actual_backend_customized_specs_verified':False,'actual_fit_qualified':False,
                'one_BF16_hidden_activation_bytes':32768*config['hidden_size']*2,
                'one_full_FP32_attention_score_matrix_bytes':config['num_attention_heads']*32768**2*4})
        assert result[0]['independent_KV_layers']==15 and result[1]['independent_KV_layers']==60
        assert result[0]['logical_steady_KV_bytes_per_request_per_rank']==207618048
        assert result[1]['logical_steady_KV_bytes_per_request_per_rank']==3523215360
        assert result[1]['native_layout_cases']['uniform_page']['native_bound_per_request_per_rank']==4375183360
        assert result[2]['native_layout_cases']['uniform_page']['native_bound_per_request_per_rank']*2==4375183360
        assert result[1]['full_attention_only_bytes_per_request_per_rank']*2>4831838208
    finally:sys.modules.pop(mod.__name__,None)
    sources=[NATIVE,ROOT/'models/gemma-4-E2B-it/config.json',ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json',
        ROOT/'benchmarks/resum_context.py',ROOT/'benchmarks/run_one.py',ROOT/'data/HARNESS_README.md',ROOT/'grpo_workstation_lab/AGENTS.md']
    sources.extend(Path(x) for x in provider.PINS)
    sources.extend(HERE/name for name in ['e2b_offpolicy_admission_v1.py','e2b_offpolicy_parent_v4.py','e2b_eight_step_collector_v2_resume_20261008.py','e2b_grpo_native_v5.py','e2b-grpo-eight-request-resume-20261008-packet-v1.json'])
    sources.extend(ROOT/name for name in ['grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py','grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py','grpo_workstation_lab/adapters/qat_bf16_context32k_backward_v12.py','grpo_workstation_lab/adapters/qat_bf16_context32k_backward_v18.py','grpo_workstation_lab/adapters/qatrecomputed_engineering_update_v27.py','grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py','grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json','grpo_workstation_lab/configs/next_group_selection_32k_v2.json','grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json', 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py','benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/attention/attention.py','benchmarks/.venv/lib/python3.12/site-packages/vllm/config/vllm.py'])
    pins={};total=0
    for path in sorted(set(sources)):
        assert path.stat().st_size<2**20
        raw=path.read_bytes();total+=len(raw);assert total<32*2**20
        pins[str(path)]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    assert 'torch' not in sys.modules
    return {'schema':'grpo_combined_32K_context_source_audit_v1','source_arithmetic_checks_passed':True,'source_pins':pins,'bytes_read_for_pins':total,
        'target':{'combined_prompt_reasoning_output':32768,'templates_tools_special_tokens_counted':True,'balanced_serving_boundary':[16384,16384]},
        'native_KV_estimates':result,'runtime_validation_done':False,'framework_GPU_weights_AP_queue_actions':0,
        'central_budget_helper_owner':'root; intentionally no duplicate helper','original_8K_E2B_fullcycle_packet_remains_held':True}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true');args=parser.parse_args()
    print(json.dumps(run(),indent=2) if args.read else 'DEFAULT_OFF_SOURCE_CONFIG_ONLY')

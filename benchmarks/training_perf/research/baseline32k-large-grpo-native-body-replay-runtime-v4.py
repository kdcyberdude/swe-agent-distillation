"""Warm-prefix counterfactual on the earned fixed input; unchanged native body/head."""
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-native-body-replay-runtime-v3')
globals().update({name:value for name,value in vars(prior).items() if not name.startswith('__')})
FIXTURE = HERE/'baseline32k-large-grpo-native-body-replay-input-v4.json'
PREP = HERE/'baseline32k-large-grpo-native-body-replay-PREP-v4.json'
AP = HERE/'baseline32k-large-grpo-native-body-replay-admitted-v4.json'

def operation():
    return dict(prior.operation(),kind='large_QAT_fixed_prefix_native_warm_cache_body_diagnostic_v4',
        fresh_prefix_cache=False,reset_prefix_cache_before_warm=True,warm_prompt_tokens=1240,
        warm_prompt_sha256='9096f2a7d94541986437fd3bda2a588c11850ce867e9947720ad0313a5cc9307',
        detached_unforced_warm_output_tokens=1,cold_control_q=-0.22893142700195312,
        actual_cached_tokens_required=True)

# These actual source-proven/native-v3-executed callbacks retain byte-identical code.
for name in ('check_fixture','install','uninstall'):
    function = getattr(prior,name)
    globals()[name] = FunctionType(function.__code__,globals(),name,function.__defaults__)

def terminal(witness,fixture):
    result = prior.terminal(witness,fixture)
    result.pop('fresh_cache_vs_historical_cache_unknown')
    result.update(cache_scope='Controlled warm1240 prefix; historical actual cache hits remain unknown.',
        cold_control_q=operation()['cold_control_q'],warm_minus_cold_q=witness['native_q']-operation()['cold_control_q'],
        actual_target_final_chunk_computed_tokens=witness['final_chunk_computed_tokens'],
        actual_target_final_chunk_scheduled_tokens=witness['final_chunk_scheduled_tokens'])
    return result

def run_native(output,fixture,factory=None,sampling_factory=None):
    if factory is None:
        from vllm import LLM,SamplingParams
        factory,sampling_factory = LLM,SamplingParams
    check_fixture(fixture)
    warm = fixture['prompt_token_ids'][:1240]
    require(hashlib.sha256(json.dumps(warm,separators=(',',':')).encode()).hexdigest()
        == operation()['warm_prompt_sha256'],'Exact earned previous1240-token prompt')
    engine = None;installed = False
    try:
        engine = factory(**engine_options())
        require(engine.reset_prefix_cache() is True,'Actual native cache reset before controlled warm prefix')
        params = sampling_factory(temperature=1,top_p=1,top_k=0,max_tokens=1,logprobs=0)
        warm_answers = engine.generate([{'prompt_token_ids':warm}],params,use_tqdm=False)
        require(len(warm_answers) == 1 and len(warm_answers[0].outputs) == 1
            and len(warm_answers[0].outputs[0].token_ids) <= 1,'One bounded unforced warm output')
        write(Path(output)/'discarded-warm-output.json',dict(prompt_tokens=1240,
            prompt_sha256=operation()['warm_prompt_sha256'],
            token_ids=list(warm_answers[0].outputs[0].token_ids),not_an_earned_rollout=True,
            historical_generated223_actions_replayed=False,tools_called=0,rewards_created=0,optimizer_steps=0))
        result = engine.collective_rpc(install,timeout=30,args=({'fixture':fixture,'output':str(output)},))
        require(len(result) == 1 and result[0]['installed'],'One actual native worker observer after warmup')
        installed = True
        answers = engine.generate([{'prompt_token_ids':fixture['prompt_token_ids']}],params,use_tqdm=False)
        require(len(answers) == 1 and len(answers[0].outputs) == 1
            and len(answers[0].outputs[0].token_ids) <= 1,'One bounded unforced target output')
        write(Path(output)/'discarded-detached-output.json',dict(token_ids=list(answers[0].outputs[0].token_ids),
            not_an_earned_rollout=True,original_behavior_not_replaced=True,tools_called=0,rewards_created=0,optimizer_steps=0))
        witness = read(Path(output)/'native-body-witness.json')
        require(witness['final_chunk_computed_tokens']+witness['final_chunk_scheduled_tokens'] == 1610,
            'Actual final query covers exact represented target')
        conclusion = terminal(witness,fixture)
        write(Path(output)/'diagnostic-result.json',conclusion)
        return conclusion
    finally:
        if engine is not None:
            try:
                if installed:
                    write(Path(output)/'observer-teardown.json',dict(actual_workers=engine.collective_rpc(uninstall,timeout=15)))
            finally:
                engine.llm_engine.engine_core.shutdown(timeout=15)

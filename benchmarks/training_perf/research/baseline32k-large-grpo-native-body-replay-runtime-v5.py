"""Retain native API cache-hit counts; body/head/cache arithmetic stays version4."""
from pathlib import Path
from types import FunctionType
base = __import__('baseline32k-large-grpo-native-body-replay-runtime-v4')
globals().update({name:value for name,value in vars(base).items() if not name.startswith('__')})
prior = base
FIXTURE = HERE/'baseline32k-large-grpo-native-body-replay-input-v5.json'
PREP = HERE/'baseline32k-large-grpo-native-body-replay-PREP-v5.json'
AP = HERE/'baseline32k-large-grpo-native-body-replay-admitted-v5.json'

def operation():
    return dict(prior.operation(),kind='large_QAT_fixed_prefix_native_warm_cache_body_diagnostic_v5',
        native_RequestOutput_cache_hits_required=True)

for name in ('check_fixture','install','uninstall'):
    function = getattr(prior,name)
    globals()[name] = FunctionType(function.__code__,globals(),name,function.__defaults__)
terminal = prior.terminal
original_run = FunctionType(prior.run_native.__code__,globals(),'original_run',prior.run_native.__defaults__)

def run_native(output,fixture,factory=None,sampling_factory=None):
    if factory is None:
        from vllm import LLM,SamplingParams
        factory,sampling_factory = LLM,SamplingParams
    def observed_factory(**kwargs):
        engine = factory(**kwargs)
        original_generate = engine.generate
        def measured_generate(prompts,params,use_tqdm):
            answers = original_generate(prompts,params,use_tqdm=use_tqdm)
            length = len(prompts[0]['prompt_token_ids'])
            require(length in (1240,1610) and len(answers) == 1,'One actual declared native API output')
            hits = answers[0].num_cached_tokens
            write(Path(output)/('warm-prefix-cache.json' if length == 1240 else 'target-prefix-cache.json'),
                dict(checked_at_UTC=utc(),actual_prompt_tokens=length,actual_num_cached_tokens=hits,
                    metric_source='Native RequestOutput.num_cached_tokens, copied unchanged from EngineCore prefill_stats.',
                    initial_cache_hit_tokens_are_not_final_chunk_computed_offset=True,
                    historical_cache_hit_tokens=None,no_model_or_sampling_change=True))
            require(type(hits) is int and 0 <= hits <= length,'Actual required native cache-hit metric must be known')
            return answers
        engine.generate = measured_generate
        return engine
    return original_run(output,fixture,observed_factory,sampling_factory)

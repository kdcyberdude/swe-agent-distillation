"""Installed native forwarding/cache/scheduler checks without model or GPU tensors."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace as S

import torch
import vllm.compilation.decorators as decorators
from vllm.config import AttentionConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.model_executor.models.gemma4 import Gemma4Model
from vllm.model_executor.models.gemma4_mtp import Gemma4MTP
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

originals = {cls: (cls.__call__, cls.forward) for cls in (Gemma4Model, Gemma4MTP)}
import inference_31b_mtp4_lanes12 as candidate
from inference_31b_mtp4_choice_cache import seed_model

model = ModelConfig(model='/target', dtype='bfloat16', max_model_len=32768, quantization='compressed-tensors', language_model_only=True)
parallel = ParallelConfig(tensor_parallel_size=1, pipeline_parallel_size=6, data_parallel_size=1, distributed_executor_backend='mp')
spec = SpeculativeConfig(model='/assistant', method='mtp', num_speculative_tokens=4, quantization=None,
    target_model_config=model, target_parallel_config=parallel, rejection_sample_method='standard')
c = VllmConfig(model_config=model, parallel_config=parallel, speculative_config=spec,
    device_config=DeviceConfig(device='cpu'), attention_config=AttentionConfig(backend='TRITON_ATTN'),
    scheduler_config=SchedulerConfig(max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=2048, max_num_scheduled_tokens=1024,
        is_encoder_decoder=False, async_scheduling=True))
c.scheduler_config.disable_hybrid_kv_cache_manager = False
assert c.max_concurrent_batches == 7 and c.max_in_flight_tokens == 14336
for cls in originals:
    assert cls.__call__.__wrapped__ is originals[cls][0] and cls.forward is originals[cls][1]
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    obj.vllm_config = c
    seed_model(obj)
    obj.compilation_config = c.compilation_config
    obj.do_not_compile = False
    native_load = decorators._try_load_aot_compiled_fn
    class NativePathReached(Exception):
        pass
    def boundary(instance, path):
        cache = Path(path).parent.parent/'inductor_cache'
        receipt = json.loads(Path('/kaggle/working/kernel_choice_seeds', f'{os.getpid()}_{cls.__name__}.json').read_text())
        assert str(cache) == receipt['cache']
        raise NativePathReached
    decorators._try_load_aot_compiled_fn = boundary
    try:
        try:
            obj()
        except NativePathReached:
            pass
        else:
            raise AssertionError('Actual native AOT path boundary not reached')
    finally:
        decorators._try_load_aot_compiled_fn = native_load
    # Exercise the actual native __call__ fast path and exception propagation.
    obj.do_not_compile = True
    obj.forward = lambda value: value
    assert obj(123) == 123
    assert obj._gemma31b_choices_seeded
    def fail(value):
        raise RuntimeError('native forward failure')
    obj.forward = fail
    try:
        obj(0)
    except RuntimeError as error:
        assert str(error) == 'native forward failure'
    else:
        raise AssertionError('Native failure swallowed')
assert candidate.TwelveLaneScheduler._update_after_schedule is AsyncScheduler._update_after_schedule
assert candidate.TwelveLaneScheduler._update_request_with_output is AsyncScheduler._update_request_with_output
assert '_update_after_schedule' in candidate.ISOLATED_SCHEDULE.__code__.co_names
full = FullAttentionSpec(block_size=16, num_kv_heads=4, head_size=512, dtype=torch.bfloat16)
local = SlidingWindowSpec(block_size=16, num_kv_heads=16, head_size=256, dtype=torch.bfloat16, sliding_window=1024)
worker = S(rank=0, vllm_config=c, model_runner=S(kv_cache_config=S(num_blocks=100,
    kv_cache_layout='LBNHC', kv_cache_groups=[S(layer_names=['full'], kv_cache_spec=full), S(layer_names=['local'], kv_cache_spec=local)])))
memory = candidate.TwelveLaneWitness.gemma31b_KV_witness(worker)
assert memory['max_requests'] == 12 and memory['capacity'] == 2048 and memory['max_in_flight_tokens'] == 14336
assert memory['groups'][1]['specs']['group']['max_memory_bytes'] == 251920384
from transformers import AutoConfig
from vllm.transformers_utils.configs.gemma4 import gemma4_layer_config
from vllm.v1.core.kv_cache_utils import get_kv_cache_groups, get_kv_cache_config_from_groups, resolve_kv_cache_block_sizes, _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.request import Request
from vllm.sampling_params import SamplingParams
from vllm.v1.structured_output import StructuredOutputManager

c.cache_config.enable_prefix_caching = False
c.cache_config.kv_cache_layout = 'LBNHC'
hf = AutoConfig.from_pretrained('/target', local_files_only=True).text_config
specs = {}
for index, kind in enumerate(hf.layer_types):
    layer = gemma4_layer_config(hf, index)
    args = dict(block_size=16, num_kv_heads=layer.num_key_value_heads, head_size=layer.head_dim, dtype=torch.bfloat16)
    specs[f'model.layers.{index}.self_attn.attn'] = FullAttentionSpec(**args) if kind == 'full_attention' else SlidingWindowSpec(**args, sliding_window=1024)
groups = get_kv_cache_groups(c, specs)
# Integer pool descriptors with the preceding GPU run's actual smallest block
# count. No backing GPU storage or model tensors are allocated.
native_blocks = int(os.environ['GEMMA31B_CPU_KV_BLOCKS'])
pool = get_kv_cache_config_from_groups(c, groups, native_blocks*_pool_bytes_per_block(groups))
assert pool.num_blocks == native_blocks
c.cache_config.num_gpu_blocks = pool.num_blocks
register_all_kvcache_specs(c)
block_size, hash_block_size = resolve_kv_cache_block_sizes(pool, c)
actual_waiting_first = candidate.WAITING_FIRST_SCHEDULE
assert '_update_after_schedule' in actual_waiting_first.__code__.co_names
comparisons = {}
try:
    for tokens in (8193, 31489):
        phases = {}
        for mode in ('running_first', 'waiting_first'):
            candidate.WAITING_FIRST_SCHEDULE = candidate.ISOLATED_SCHEDULE if mode == 'running_first' else actual_waiting_first
            scheduler = candidate.TwelveLaneScheduler(c, pool, StructuredOutputManager(c), block_size=block_size, hash_block_size=hash_block_size)
            assert scheduler.max_num_scheduled_tokens == 1024 and scheduler.scheduler_config.max_num_batched_tokens == 2048
            candidate.MODE.write_text(json.dumps(dict(phase=f'CPU_{tokens}_{mode}', isolated=True, token_budget=1024)))
            for i in range(12):
                request = Request(request_id=f'CPU{i}', prompt_token_ids=[1]*tokens,
                    sampling_params=SamplingParams(temperature=0, max_tokens=1024), pooling_params=None)
                scheduler.add_request(request)
            dispatches = []
            for _ in range(7):
                output = scheduler.schedule()
                dispatches.append(output.total_num_scheduled_tokens)
                assert len(output.num_scheduled_tokens) == 1
            assert dispatches == [1024]*7
            phases[mode] = dict(dispatches=dispatches, running=len(scheduler.running), waiting=len(scheduler.waiting))
        comparisons[str(tokens)] = phases
finally:
    candidate.WAITING_FIRST_SCHEDULE = actual_waiting_first
assert comparisons['8193']['running_first']['running'] == 1
assert comparisons['8193']['waiting_first']['running'] == 7
assert not torch.cuda.is_initialized()
print(json.dumps(dict(CPU_only=True, GPU_devices=0, model_tensors=0,
    native_forward_and_failure_propagation_passed=True, native_forward_methods_unchanged=True,
    seeded_roots_match_actual_native_AOT_load_paths=True,
    native_placeholder_and_eligibility_methods_preserved=True, native_KV_observer_passed=True,
    actual_native_scheduler_seven_dispatches=dispatches, conservative_native_inflight_reservation=c.max_in_flight_tokens,
    actual_native_block_pool_count=native_blocks, native_admission_order_comparisons=comparisons,
    waiting_first_admits_seven_without_changing_native_KV_or_dispatch=True,
    private_cache_roots=[json.loads(p.read_text()) for p in Path('/kaggle/working/kernel_choice_seeds').glob('*.json')],
    memory_observer=memory, native_call_sha256={cls.__name__: hashlib.sha256(inspect.getsource(fn[0]).encode()).hexdigest() for cls, fn in originals.items()},
    scope='CPU constructor/cache path/native call dispatch and read-only KV observer only. GPU cache consumption, numerical equivalence, live memory and performance remain gated.')))

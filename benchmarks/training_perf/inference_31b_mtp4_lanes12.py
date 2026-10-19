"""Native PP6/12slots: preserve2K compile capacity with native1K dispatch."""
import json
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from inference_31b_request_pipeline import ISOLATED_SCHEDULE, MODE, STEPS, rotate_after_scheduled
from inference_31b_waiting_first import WAITING_FIRST_SCHEDULE
from inference_31b_mtp4_worker import FourDraftWorkerExtension
from inference_31b_mtp4_choice_cache import install

install()


class TwelveLaneScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parallel, spec = self.parallel_config, self.vllm_config.speculative_config
        if ((parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 6, 1)
                or not self.scheduler_config.async_scheduling or self.max_num_running_reqs != 12
                or self.max_num_scheduled_tokens != 1024 or self.cache_config.enable_prefix_caching
                or self.scheduler_config.max_num_batched_tokens != 2048
                or self.max_model_len != 32768 or not self.vllm_config.use_v2_model_runner
                or self.lora_config is not None or self.is_encoder_decoder
                or self.vllm_config.max_concurrent_batches != 7 or self.vllm_config.max_in_flight_tokens != 14336
                or spec is None or spec.method != 'mtp' or spec.num_speculative_tokens != 4):
            raise ValueError('Require TP1PP6DP1/MTP4/12requests/2Kbuffers/native1K/seven slots/native KV admission')

    def schedule(self, throttle_prefills=False):
        mode = json.loads(MODE.read_text())
        isolated = mode['isolated']
        if type(isolated) is not bool or mode.get('token_budget', 1024) != 1024:
            raise ValueError('Require the original1K singleton selector')
        output = WAITING_FIRST_SCHEDULE(self, throttle_prefills) if isolated else super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens > 1024:
            raise ValueError('Native1K token capacity exceeded')
        if isolated:
            rotate_after_scheduled(self.running, output.num_scheduled_tokens)
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(), phase=mode['phase'],
                isolated=isolated, speculative=True, scheduled=dict(output.num_scheduled_tokens),
                total_tokens=output.total_num_scheduled_tokens, running=len(self.running), waiting=len(self.waiting),
                pipeline_batches=self.vllm_config.max_concurrent_batches, token_budget=1024,
                engine_capacity=self.scheduler_config.max_num_batched_tokens,
                native_scheduled_token_capacity=self.max_num_scheduled_tokens, max_requests=self.max_num_running_reqs))+'\n')
        return output


class TwelveLaneWitness(FourDraftWorkerExtension):
    def gemma31b_KV_witness(self):
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
        runner = self.model_runner
        config = runner.kv_cache_config
        groups = []
        for group in config.kv_cache_groups:
            spec = group.kv_cache_spec
            specs = spec.kv_cache_specs if isinstance(spec, UniformTypeKVCacheSpecs) else {'group': spec}
            groups.append(dict(layers=group.layer_names, specs={name:dict(kind=type(s).__name__,
                block_size=s.block_size, page_bytes=s.page_size_bytes,
                max_memory_bytes=s.max_memory_usage_bytes(self.vllm_config)) for name, s in specs.items()}))
        return dict(rank=self.rank, num_blocks=config.num_blocks, groups=groups,
            hybrid_disabled=self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager,
            max_requests=self.vllm_config.scheduler_config.max_num_seqs,
            capacity=self.vllm_config.scheduler_config.max_num_batched_tokens,
            max_in_flight_tokens=self.vllm_config.max_in_flight_tokens,
            layout=str(config.kv_cache_layout))

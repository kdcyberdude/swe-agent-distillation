"""Bounded native QAT/BF16/V2/Gemma4-assistant compatibility, without MFU claims."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request


def validate_runtime(value, *, draft_tokens=2):
    if (value['runner_module'] != 'vllm.v1.worker.gpu.model_runner'
            or draft_tokens not in (2, 4) or value['speculator'] != 'Gemma4Speculator'
            or value['method'] != 'mtp' or value['drafts'] != draft_tokens
            or value['rejection_method'] != 'standard' or value['target_quantization'] != 'compressed-tensors'
            or value['target_dtype'] != 'torch.bfloat16' or value['draft_dtype'] != 'torch.bfloat16'
            or value['draft_quantization'] is not None or not value['shared_embeddings']
            or not value['observer_installed']
            or any(value['successful_native_calls'][key] <= 0 for key in ('propose', 'verify'))
            or len(value['kv_sharing_targets']) != 4
            or any(not target or not target.endswith(f'.layers.{index}.self_attn.attn')
                for target, index in zip(value['kv_sharing_targets'], (13, 13, 13, 14), strict=True))):
        raise ValueError('Actual native MTP/V2/standard verification, original QAT/BF16 or target sharing differs')


def worker(capture, reference, output, *, scheduler_cls=None, draft_tokens=2):
    if draft_tokens not in (2, 4):
        raise ValueError('The native witness admits only two or four MTP drafts')
    extra = {}
    if scheduler_cls is not None:
        expected = 'MtpObservedScheduler' if draft_tokens == 2 else 'Mtp4ObservedScheduler'
        if scheduler_cls != 'inference_adk_qat_mtp_scheduler.'+expected:
            raise ValueError('Require the separately guarded native MTP committed-position observer')
        os.environ['VLLM_QAT_SPEC_WORK'] = str(output/'step_work')
        extra['scheduler_cls'] = scheduler_cls
    settings = json.loads((reference/'witness.json').read_text())
    requests = capture/settings['requests_file']
    model, assistant = Path('/model'), reference/'assistant'
    if (sha(requests) != settings['requests_sha256'] or sha(model/'config.json') != CONFIG_SHA
            or sha(model/'model.safetensors') != CHECKPOINT_SHA
            or any(sha(assistant/row['name']) != row['sha256'] for row in settings['assistant_files'])):
        raise ValueError('Original target/input or verified assistant files changed')
    row = read_request(requests)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    import torch
    from vllm import LLM, SamplingParams
    if scheduler_cls is not None:
        import vllm
        from inference_adk_qat_spec_witness import INPUT_PROCESSOR_SHA
        if sha(Path(vllm.__file__).parent/'v1/engine/input_processor.py') != INPUT_PROCESSOR_SHA:
            raise ValueError('Native request ID randomization contract changed')
    validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir(exist_ok=False)
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_mtp_worker.MtpWorkerExtension',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=draft_tokens,
            quantization=None, rejection_sample_method='standard'), **extra)
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.model_config.dtype == torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.max_model_len == 32768
        assert config.parallel_config.distributed_executor_backend == 'uni'
        policy = llm.collective_rpc('local_attention_policy', timeout=20)[0]
        assert policy['installed'] and llm.reset_prefix_cache()
        initial_runtime = llm.collective_rpc('mtp_runtime', timeout=20, args=(True,))[0]
        responses = []
        for cases in (CASES[:4], CASES[4:]):
            params = [SamplingParams(temperature=temp, top_p=p, seed=42, max_tokens=cap)
                for name, cap, temp, p in cases]
            replies = llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in cases], params, use_tqdm=False)
            for reply, case, param in zip(replies, cases, params, strict=True):
                choice = reply.outputs[0]
                tokens = list(choice.token_ids)
                assert reply.prompt_token_ids == row['prompt_token_ids'] and 0 < len(tokens) <= param.max_tokens
                assert all(type(token) is int and token >= 0 for token in tokens)
                assert choice.finish_reason in ('length', 'stop') and type(reply.num_cached_tokens) is int
                metrics = getattr(choice, 'spec_decode_metrics', None)
                responses.append(dict(request_id=reply.request_id, generated_tokens=len(tokens),
                    case=case[0], cap=param.max_tokens, temperature=param.temperature,
                    top_p=param.top_p, seed=param.seed, prompt_tokens=len(row['prompt_token_ids']),
                    cached_tokens=reply.num_cached_tokens, output_token_ids=tokens, finish_reason=choice.finish_reason,
                    spec_decode_metrics=metrics.to_dict() if metrics is not None else None))
            (output/'responses.json').write_text(json.dumps(responses, indent=2)+'\n')
        assert responses[0]['cached_tokens'] == 0 and responses[-1]['cached_tokens'] > 0
        runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
        validate_runtime(runtime, draft_tokens=draft_tokens)
        result = dict(passed=True, GPU_UUID=visible, requests_sha256=settings['requests_sha256'],
            checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA, runtime=runtime, policy=policy,
            initial_runtime=initial_runtime, native_call_counts_exclude_initialization=True,
            native_runner='V2', async_scheduling=True, max_num_seqs=12, enforce_eager=True,
            assistant_revision=settings['assistant_revision'], responses=responses,
            raw_native_spec_metrics=[asdict(metric) for metric in llm.get_metrics() if 'spec_decode' in metric.name],
            task_quality_qualified=False, useful_MFU_qualified=False,
            scope='Five native calls on one retained actor input:128/1/2/17 greedy caps and cached '
                'temperature0.2/top-p0.95/seed42 cap128. Unchanged QAT target, nativeBF16/V2/uni/async32K '
                f'and local2D; public BF16 assistant uses {draft_tokens} native MTP drafts and standard verification. '
                'Actual proposal/rejection-sampler calls and target KV/embedding sharing are required. '
                'Runtime compatibility only: no native/non-spec token-equality, task accuracy, committed '
                'useful-work accounting, CUDAgraph, multi-GPU, throughput, energy or MFU qualification. '
                'Raw acceptance metrics cannot substitute for emitted/committed positions.')
        (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
        return result
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)

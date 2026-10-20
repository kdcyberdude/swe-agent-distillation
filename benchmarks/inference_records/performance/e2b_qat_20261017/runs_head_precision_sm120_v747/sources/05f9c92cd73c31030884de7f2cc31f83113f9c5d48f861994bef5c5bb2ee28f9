"""Capture actual QAT head inputs and qualify the native FP32-output operation."""
import argparse
import json
import math
import os
from pathlib import Path

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_divergence_probe import inputs


def capture_cases(llm, cases, sampling, output):
    rows = []
    for index, case in enumerate(cases):
        tag = 'case' + str(index)
        for phase in ('before', 'capture', 'after'):
            assert llm.reset_prefix_cache()
            if phase == 'capture':
                assert llm.collective_rpc('begin_head_capture', timeout=20, args=(tag,))[0]['enabled']
            reply, = llm.generate([dict(prompt_token_ids=case['prompt_token_ids'])],
                sampling(temperature=0., seed=42, max_tokens=1, logprobs=10), use_tqdm=False)
            choice, = reply.outputs
            tokens = list(choice.token_ids)
            assert reply.prompt_token_ids == case['prompt_token_ids'] and len(tokens) == 1
            assert reply.num_cached_tokens == 0 and choice.finish_reason in ('stop', 'length')
            assert len(choice.logprobs) == 1 and len(choice.logprobs[0]) >= 2 and tokens[0] in choice.logprobs[0]
            assert all(math.isfinite(value.logprob) for value in choice.logprobs[0].values())
            capture = llm.collective_rpc('end_head_capture', timeout=20, args=(tokens[0],))[0] if phase == 'capture' else None
            row = dict(tag=tag, phase=phase, dataset=case['dataset'], index=case['index'], rank=case['rank'],
                request_id=reply.request_id, prompt_token_ids=reply.prompt_token_ids, output_token_ids=tokens,
                finish_reason=choice.finish_reason, cached_tokens=reply.num_cached_tokens, capture=capture,
                logprobs={str(token): value.logprob for token, value in choice.logprobs[0].items()})
            with (output / 'model_calls.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            rows.append(row)
    neutral = all(len({(tuple(row['output_token_ids']), row['finish_reason']) for row in rows if row['tag'] == tag}) == 1
                  for tag in ('case0', 'case1', 'case2'))
    assert len(rows) == 9
    return dict(capture_token_neutral=neutral, responses=rows)


def worker(capture, reference, output):
    manifest, cases = inputs(capture)
    protocol = json.loads((capture / 'head_protocol.json').read_text())
    assert sha(capture / 'head_protocol.json') == manifest['head_protocol_sha256']
    tolerance = protocol['operation']['tolerances']
    assert tolerance['FP32_max_absolute_error_divided_by_max_1_max_abs_reference'] == 2**-16
    assert tolerance['FP32_RMS_error_divided_by_max_1_RMS_reference'] == 2**-18
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert visible == manifest['GPU_UUID']
    settings = json.loads((reference / 'witness.json').read_text())
    model, assistant = Path('/model'), reference / 'assistant'
    from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA
    assert sha(model / 'model.safetensors') == CHECKPOINT_SHA and sha(model / 'config.json') == CONFIG_SHA
    assert all(sha(assistant / row['name']) == row['sha256'] for row in settings['assistant_files'])
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from inference_adk_qat_mtp_compatibility import validate_runtime
    expected_source, = [value for path, value in protocol['native_source_sha256'].items() if path.endswith('logits_processor.py')]
    assert sha(Path(vllm.__file__).parent / 'model_executor/layers/logits_processor.py') == expected_source
    validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir()
    os.environ['VLLM_QAT_SPEC_WORK'] = str(output / 'step_work')
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_head_capture_worker_v2.HeadCaptureWorkerExtension',
        scheduler_cls='inference_adk_qat_mtp_scheduler.MtpObservedScheduler',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=2,
            quantization=None, rejection_sample_method='standard'))
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.cache_config.enable_prefix_caching and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.dtype == torch.bfloat16 and config.model_config.max_model_len == 32768
        assert config.parallel_config.distributed_executor_backend == 'uni'
        llm.collective_rpc('mtp_runtime', timeout=20, args=(True,))
        warm, = llm.generate([dict(prompt_token_ids=cases[0]['prompt_token_ids'])],
            SamplingParams(temperature=0., seed=42, max_tokens=17), use_tqdm=False)
        (output / 'warm_control.json').write_text(json.dumps(dict(prompt_token_ids=warm.prompt_token_ids,
            output_token_ids=list(warm.outputs[0].token_ids), finish_reason=warm.outputs[0].finish_reason)) + '\n')
        runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
        validate_runtime(runtime, draft_tokens=2)
        installed = llm.collective_rpc('install_head_capture', timeout=20, args=(str(output / 'captured_head'),))[0]
        observed = capture_cases(llm, cases, SamplingParams, output)
        operation = llm.collective_rpc('evaluate_head_precision', timeout=200,
            args=(str(output / 'head_operation'), observed['capture_token_neutral']))[0]
        result = dict(passed=operation['passed'] and observed['capture_token_neutral'], GPU_UUID=visible,
            APC_enabled=True, checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA,
            requests_sha256=manifest['requests_sha256'], protocol_sha256=manifest['head_protocol_sha256'],
            runtime=runtime, installed=installed, observations=observed, operation=operation,
            full_model_precision_changed=False, quality_or_MFU_qualified=False,
            scope='Actual target-only BF16 head input/weight capture, capture-off/on/off token controls, '
                'and native BF16/FP32-output/BF16 operation replays on the identical represented operands. '
                'All262144vocabulary columns use FP64CPU matrix and softcap references for the three rows, '
                'at M1andM3, with predeclared error/outlier/memory gates and bounded operation timing. '
                'Generation precision is unchanged. No full-model precision candidate, original cached-decode '
                'trajectory, productionB128/graphs/full32K, task-quality, causal regression attribution, '
                'whole-job speed/energy or >50%MFUqualification.')
        (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
        if not result['passed']:
            raise ValueError('Actual head numerical or capture control failed; preserve all outcomes')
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

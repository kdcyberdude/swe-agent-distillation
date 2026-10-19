"""Bounded native/fast/native MTP4 witness; no MFU or task-quality claim."""
import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import shutil

import inference_adk_qat_attention_probe as runner
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request

PHASES = (('native_before', False), ('fast_prefill', True), ('native_after', False))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def options(assistant, enabled):
    return dict(model='/model', dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_fast_prefill_worker.FastPrefillMtpWorkerExtension',
        kv_sharing_fast_prefill=enabled,
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=4,
            quantization=None, rejection_sample_method='standard'))


def compare(phases):
    if len(phases) != 3 or any(len(phase['responses']) != len(CASES) for phase in phases):
        raise ValueError('Require all five original responses in each of three phases')
    fields = ('case', 'cap', 'temperature', 'top_p', 'seed', 'prompt_tokens',
        'output_token_ids', 'generated_tokens', 'finish_reason')
    rows = []
    for before, candidate, after in zip(*(phase['responses'] for phase in phases), strict=True):
        native_equal = {key: before[key] == after[key] for key in fields}
        candidate_equal = {key: before[key] == candidate[key] for key in fields}
        rows.append(dict(case=before['case'], native_repeat_equal=native_equal,
            candidate_equal=candidate_equal, native_repeat_passed=all(native_equal.values()),
            candidate_passed=all(candidate_equal.values()),
            cached_tokens_equal=before['cached_tokens'] == candidate['cached_tokens'] == after['cached_tokens']))
    native = all(row['native_repeat_passed'] for row in rows)
    candidate = all(row['candidate_passed'] for row in rows)
    return dict(passed=native and candidate, native_repeat_passed=native, candidate_passed=candidate,
        failure_category=None if native and candidate else
            ('native_repeat_unstable' if not native else 'candidate_output_or_stop_difference'), cases=rows)


def worker(capture, reference, output, *, timing=False):
    settings = json.loads((reference / 'witness.json').read_text())
    requests = capture / settings['requests_file']
    model, assistant = Path('/model'), reference / 'assistant'
    if (runner.sha(requests) != settings['requests_sha256']
            or runner.sha(model / 'config.json') != CONFIG_SHA
            or runner.sha(model / 'model.safetensors') != CHECKPOINT_SHA
            or any(runner.sha(assistant / item['name']) != item['sha256'] for item in settings['assistant_files'])):
        raise ValueError('Original target, actor input or verified assistant changed')
    prompt = read_request(requests)['prompt_token_ids']
    import torch
    from vllm import LLM, SamplingParams
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    runner.validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir(exist_ok=False)
    phases = []
    for name, enabled in PHASES:
        if shutil.disk_usage(output).free < 32 * 2**30:
            raise RuntimeError('Require32GiB scratch headroom before each model phase')
        llm = LLM(**options(assistant, enabled))
        try:
            config = llm.llm_engine.vllm_config
            assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
            assert config.model_config.dtype == torch.bfloat16 and config.model_config.max_model_len == 32768
            assert config.cache_config.kv_sharing_fast_prefill == enabled
            assert config.cache_config.cache_dtype in ('auto', 'bfloat16')
            assert llm.reset_prefix_cache()
            llm.collective_rpc('mtp_runtime', timeout=20, args=(True,))
            initial = llm.collective_rpc('fast_prefill_policy', timeout=20, args=(True,))[0]
            assert initial['installed'] and initial['enabled'] == initial['model_enabled'] == initial['runner_helper_installed'] == enabled
            responses = []
            for cases in (CASES[:4], CASES[4:]):
                params = [SamplingParams(temperature=temp, top_p=p, seed=42, max_tokens=cap)
                    for case, cap, temp, p in cases]
                if timing:
                    from inference_adk_qat_fast_prefill_timing import timed_generate
                    replies = timed_generate(llm, prompt, params, cases, output, name)
                else:
                    replies = llm.generate([dict(prompt_token_ids=prompt) for _ in cases], params, use_tqdm=False)
                for reply, case, param in zip(replies, cases, params, strict=True):
                    choice = reply.outputs[0]
                    tokens = list(choice.token_ids)
                    assert reply.prompt_token_ids == prompt and 0 < len(tokens) <= param.max_tokens
                    assert type(reply.num_cached_tokens) is int and choice.finish_reason in ('length', 'stop')
                    assert len(prompt) + len(tokens) <= 32768 and all(type(token) is int and token >= 0 for token in tokens)
                    responses.append(dict(case=case[0], cap=param.max_tokens, temperature=param.temperature,
                        top_p=param.top_p, seed=param.seed, prompt_tokens=len(prompt),
                        cached_tokens=reply.num_cached_tokens, output_token_ids=tokens,
                        generated_tokens=len(tokens), finish_reason=choice.finish_reason))
                write(output / (name + '_responses.json'), responses)
            assert responses[0]['cached_tokens'] == 0 and responses[-1]['cached_tokens'] > 0
            runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
            validate_runtime(runtime, draft_tokens=4)
            policy = llm.collective_rpc('fast_prefill_policy', timeout=20)[0]
            prefill = llm.collective_rpc('prefill_attention_policy', timeout=20)[0]
            assert prefill['installed'] and prefill['enabled'] and prefill['selected_calls'] > 0
            assert policy['installed'] and policy['enabled'] == policy['model_enabled'] == policy['runner_helper_installed'] == enabled
            assert (policy['counts']['calls'] > 0) == enabled
            assert (policy['counts']['reduced_calls'] > 0) == enabled
            if enabled:
                assert 0 < policy['counts']['selected_rows'] < policy['counts']['input_rows']
            phases.append(dict(name=name, enabled=enabled, responses=responses,
                runtime=runtime, policy=policy, prefill_policy=prefill))
            write(output / 'phases.json', phases)
        finally:
            llm.llm_engine.engine_core.shutdown(timeout=10)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
    comparison = compare(phases)
    result = dict(passed=comparison['passed'], GPU_UUID=visible, phases=phases, comparison=comparison,
        checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA,
        requests_sha256=settings['requests_sha256'], assistant_revision=settings['assistant_revision'],
        native_MTP4_standard_verifier=True, enforce_eager=True, context_ceiling=32768,
        native_config_guard_experimental_exception=True, committed_work_qualified=False,
        task_quality_qualified=False, useful_MFU_qualified=False,
        scope='Three sequential native/fast/native engines on the original actor prompt and five original '
            'natural-stop controls. Explicit native MTP4/QAT/BF16/V2/uni/async/M32 and unchanged standard '
            'verification. Require actual reduced target rows and native repetition separately from '
            'candidate output/stop equality. No original strict work observer is weakened or used with '
            'unsupported metadata. No CUDAgraph/DP6, task accuracy, speed or useful-MFU qualification.')
    write(output / 'results.json', result)
    if not result['passed']:
        raise ValueError('Fast-prefill model witness failed: ' + str(comparison['failure_category']))


def run(spec, output, *, worker_script=None):
    overlay = Path(spec['overlay'])
    if runner.sha(overlay) != spec['overlay_sha256'] or not overlay.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Private config overlay changed')
    source = inspect.getsource(runner.run)
    anchor = "    env = dict(CUDA_VISIBLE_DEVICES=expected, PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1',"
    added = "    command += ['--mount', f'type=bind,src={spec[\"overlay\"]},dst={spec[\"overlay_destination\"]},readonly']\n"
    assert source.count(anchor) == 1
    changed = source.replace(anchor, added + anchor)
    assert changed.replace(added + anchor, anchor) == source
    namespace = dict(vars(runner))
    exec(compile(changed, '<private-overlay-host-launch>', 'exec'), namespace)
    namespace['run'](spec, output, projection=True, worker_script=worker_script or Path(__file__).name)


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
        run(json.loads(args.spec.read_text()), args.output)

"""Observe next-token differences on fixed shared contexts, without grading."""
import argparse
import json
import math
import os
from pathlib import Path

from inference_adk_qat_attention_probe import run, sha, validate_device_identity

PHASES = (('native_before', False), ('M32', True), ('native_after', False))


def inputs(capture):
    manifest = json.loads((capture / 'manifest.json').read_text())
    path = capture / 'requests.jsonl'
    if sha(path) != manifest['requests_sha256']:
        raise ValueError('Frozen diagnostic requests changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if (len(rows) != 3 or len({(row['dataset'], row['index']) for row in rows}) != 3
            or sum(row['role'] == 'first_actual_token_divergence' for row in rows) != 1
            or sum(row['role'] == 'token_identical_control' for row in rows) != 2
            or any(row['rank'] != manifest['physical_rank'] or row['index'] % 6 != row['rank']
                   or row['parameters'] != dict(temperature=0., seed=42, max_tokens=1)
                   or not row['prompt_token_ids'] or len(row['prompt_token_ids']) + 1 > 32768
                   or any(type(token) is not int or token < 0 for token in row['prompt_token_ids'])
                   for row in rows)):
        raise ValueError('Require the three unchanged routed numerical inputs')
    return manifest, rows


def observe(llm, cases, sampling, output):
    records, phases = [], []

    def generate(phase, kind, selected, logprobs, reset):
        if reset and not llm.reset_prefix_cache():
            raise ValueError('Native prefix cache did not reset')
        params = sampling(temperature=0., seed=42, max_tokens=1, logprobs=logprobs)
        replies = llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for row in selected],
                               params, use_tqdm=False)
        if len(replies) != len(selected):
            raise ValueError('Incomplete numerical responses')
        current = []
        for case, reply in zip(selected, replies, strict=True):
            choice = reply.outputs[0]
            tokens = list(choice.token_ids)
            if (reply.prompt_token_ids != case['prompt_token_ids'] or len(tokens) != 1
                    or choice.finish_reason not in ('stop', 'length')
                    or type(reply.num_cached_tokens) is not int):
                raise ValueError('Numerical response input/usage changed')
            distribution = None
            if logprobs is not None:
                if len(choice.logprobs) != 1 or len(choice.logprobs[0]) < 2:
                    raise ValueError('Missing next-token log probabilities')
                distribution = {str(token): float(value.logprob) for token, value in choice.logprobs[0].items()}
                if str(tokens[0]) not in distribution or not all(math.isfinite(value) for value in distribution.values()):
                    raise ValueError('Missing selected-token or finite log probabilities')
            row = dict(phase=phase, kind=kind, dataset=case['dataset'], index=case['index'],
                rank=case['rank'], role=case['role'], request_id=reply.request_id,
                prompt_tokens=len(case['prompt_token_ids']), cached_tokens=reply.num_cached_tokens,
                output_token_ids=tokens, finish_reason=choice.finish_reason, logprobs=distribution)
            with (output / 'responses.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            records.append(row)
            current.append(row)
        return current

    for phase, enabled in PHASES:
        policy = llm.collective_rpc('set_prefill_attention_policy', timeout=20, args=(enabled,))[0]
        assert policy['installed'] and policy['enabled'] == enabled and policy['selected_calls'] == 0
        for case in cases:
            for kind, logprobs, reset in [('serial_before', None, True), ('serial_logprobs', 10, True),
                                         ('serial_after', None, True), ('serial_warm', 10, False)]:
                response = generate(phase, kind, [case], logprobs, reset)[0]
                if reset:
                    assert response['cached_tokens'] == 0
                else:
                    assert response['cached_tokens'] > 0
        generate(phase, 'batch_cold', cases, 10, True)
        warm = generate(phase, 'batch_warm', cases, 10, False)
        assert all(row['cached_tokens'] > 0 for row in warm)
        policy = llm.collective_rpc('prefill_attention_policy', timeout=20)[0]
        assert policy['installed'] and policy['enabled'] == enabled
        assert policy['query_tile'] == 32 and policy['helper_sha256'] == 'd52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'
        assert policy['selected_calls'] > 0 if enabled else policy['selected_calls'] == 0
        phases.append(dict(phase=phase, policy=policy))
        (output / 'phases.json').write_text(json.dumps(phases, indent=2) + '\n')
    assert len(records) == 54
    lookup = {(row['phase'], row['kind'], row['dataset'], row['index']): row for row in records}
    comparisons = []
    observer_neutral = True
    for phase, _ in PHASES:
        for case in cases:
            values = [lookup[phase, kind, case['dataset'], case['index']] for kind in
                      ('serial_before', 'serial_logprobs', 'serial_after')]
            observer_neutral &= len({(tuple(row['output_token_ids']), row['finish_reason']) for row in values}) == 1
    for case in cases:
        for kind in ('serial_logprobs', 'serial_warm', 'batch_cold', 'batch_warm'):
            a, b, c = [lookup[phase, kind, case['dataset'], case['index']] for phase, _ in PHASES]
            common = set(a['logprobs']) & set(b['logprobs']) & set(c['logprobs'])
            comparisons.append(dict(dataset=case['dataset'], index=case['index'], kind=kind,
                native_tokens_repeat=a['output_token_ids'] == c['output_token_ids'],
                candidate_token_changed=a['output_token_ids'] != b['output_token_ids'],
                shared_top_tokens=len(common),
                native_repeat_max_logprob_delta=max((abs(a['logprobs'][token] - c['logprobs'][token]) for token in common), default=None),
                candidate_max_logprob_delta=max((abs(a['logprobs'][token] - b['logprobs'][token]) for token in common), default=None),
                top_two_logprob_gaps={name: sorted(row['logprobs'].values(), reverse=True)[0] -
                    sorted(row['logprobs'].values(), reverse=True)[1] for name, row in [('before', a), ('M32', b), ('after', c)]}))
    return dict(phases=phases, responses=records, comparisons=comparisons,
        observer_token_neutral=bool(observer_neutral),
        native_tokens_repeat=all(row['native_tokens_repeat'] for row in comparisons),
        candidate_token_changes=sum(row['candidate_token_changed'] for row in comparisons))


def worker(capture, reference, output):
    manifest, cases = inputs(capture)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert visible == manifest['GPU_UUID']
    settings = json.loads((reference / 'witness.json').read_text())
    model, assistant = Path('/model'), reference / 'assistant'
    from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA
    if (sha(model / 'config.json') != CONFIG_SHA or sha(model / 'model.safetensors') != CHECKPOINT_SHA
            or any(sha(assistant / row['name']) != row['sha256'] for row in settings['assistant_files'])):
        raise ValueError('Original QAT target or BF16 assistant changed')
    import torch
    from vllm import LLM, SamplingParams
    from inference_adk_qat_mtp_compatibility import validate_runtime
    validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir()
    os.environ['VLLM_QAT_SPEC_WORK'] = str(output / 'step_work')
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension',
        scheduler_cls='inference_adk_qat_mtp_scheduler.MtpObservedScheduler',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=2,
            quantization=None, rejection_sample_method='standard'))
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.cache_config.enable_prefix_caching and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.dtype == torch.bfloat16 and config.model_config.max_model_len == 32768
        assert config.parallel_config.distributed_executor_backend == 'uni'
        assert llm.collective_rpc('local_attention_policy', timeout=20)[0]['installed']
        llm.collective_rpc('mtp_runtime', timeout=20, args=(True,))
        warm = llm.generate([dict(prompt_token_ids=cases[0]['prompt_token_ids'])],
            SamplingParams(temperature=0., seed=42, max_tokens=17), use_tqdm=False)[0]
        (output / 'warm_control.json').write_text(json.dumps(dict(
            prompt_token_ids=warm.prompt_token_ids, output_token_ids=list(warm.outputs[0].token_ids),
            finish_reason=warm.outputs[0].finish_reason, cached_tokens=warm.num_cached_tokens)) + '\n')
        runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
        validate_runtime(runtime, draft_tokens=2)
        result = observe(llm, cases, SamplingParams, output)
        result.update(passed=True, GPU_UUID=visible, APC_enabled=True,
            checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA,
            requests_sha256=manifest['requests_sha256'], runtime=runtime,
            query5_policy=llm.collective_rpc('query5_attention_policy', timeout=20)[0],
            numerical_or_quality_promoted=False, useful_MFU_qualified=False,
            scope='One eager MTP2 engine per original physicalGPU0or2. Native/M32/native ABA phases '
                'on three label-blind shared-context inputs, serial and batch3, cold and actually reused '
                'APC prefixes. One-token numerical observations only;17-token warm control validates '
                'actual native proposal/verification. Log probabilities are sampler output, not raw '
                'logits or FP64 references. Prefix recomputation differs from original cached decode; '
                'this does not reproduce the full frozen trajectory or production batch128/graphs. '
                'Keep native repeat and observation-neutrality failures separate. No benchmark '
                'regrading, changed original caps/floors, causal whole-model attribution, task accuracy, '
                'performance/MFU, energy/bandwidth or serving promotion.'))
        (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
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

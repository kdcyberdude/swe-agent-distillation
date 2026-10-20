"""Bounded native witness for useful speculative positions, not performance."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_flops import coefficients, request_flops
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request, sha


INPUT_PROCESSOR_SHA = 'c8abd8e4e14d99929d45a7ff3b2a74898269c5e2a7fa30b826623ee85e4ce813'


def reconcile(directory, responses, ledger):
    rows = [json.loads(line) for path in directory.glob('*.jsonl')
            for line in path.read_text().splitlines()]
    headers = [row for row in rows if row['type'] == 'metadata']
    steps = [row for row in rows if row['type'] == 'step']
    if (len(headers) != 1 or headers[0]['rank'] != 0 or not steps
            or any(row['invalid_requests'] for row in steps)):
        raise ValueError('Missing/invalid native speculative position evidence')
    completed = [row for step in steps for row in step['completed_requests']]
    client_ids = {r['request_id'] for r in responses}
    by_id = {}
    for row in completed:
        internal = row['request_id']
        external = internal
        if internal not in client_ids:
            external, separator, suffix = internal.rpartition('-')
            if not separator or len(suffix) != 8 or any(c not in '0123456789abcdef' for c in suffix):
                raise ValueError('Unexpected native request ID format')
        if external not in client_ids or external in by_id:
            raise ValueError('Native request IDs do not map uniquely to client IDs')
        by_id[external] = row
    if len(client_ids) != len(responses) or set(by_id) != client_ids:
        raise ValueError('Completed request IDs do not reconcile with native outputs')
    total_flops = total_queries = total_generated = total_prefill = 0
    for response in responses:
        item = by_id[response['request_id']]
        prompt, cached, generated = (response[k] for k in ('prompt_tokens', 'cached_tokens', 'generated_tokens'))
        canonical = request_flops(ledger, prompt, cached, generated)
        if (item['prompt_tokens'] != prompt or item['cached_tokens'] != cached
                or item['generated_tokens'] != generated
                or item['computed_prompt_tokens'] != prompt - cached
                or item['queries'] != canonical['queries']
                or item['final_cursor'] != prompt + generated - 1
                or item['useful_matrix_flops'] != canonical['total']):
            raise ValueError('Committed ledger differs from independent native response totals')
        total_flops += canonical['total']
        total_queries += canonical['queries']
        total_generated += generated
        total_prefill += prompt - cached
    for field, expected in [('queries', total_queries), ('sampled_tokens', total_generated),
                            ('uncached_prefill_tokens', total_prefill), ('useful_matrix_flops', total_flops)]:
        if sum(row[field] for row in steps) != expected:
            raise ValueError('Step totals differ from completed canonical useful work')
    return dict(completed_requests=len(completed), queries=total_queries, generated_tokens=total_generated,
                computed_prompt_tokens=total_prefill, useful_matrix_flops=total_flops,
                internal_request_ids={external: row['request_id'] for external, row in by_id.items()},
                optimistic_position_adjustments=sum(row['optimistic_position_adjustments'] for row in steps),
                non_useful_scheduled_queries=sum(row['non_useful_scheduled_queries'] for row in steps),
                original_cache_and_emitted_tokens_independently_reconciled=True)


def run(model, requests, requests_sha, output, *, draft_tokens=4):
    if type(draft_tokens) is not int or draft_tokens not in (1,4):
        raise ValueError('Require the explicitly supported one/four native draft tokens')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require one explicit leased GPU UUID')
    if (sha(requests) != requests_sha or sha(model / 'config.json') != CONFIG_SHA
            or sha(model / 'model.safetensors') != CHECKPOINT_SHA):
        raise ValueError('Original checkpoint or input bytes changed')
    row = read_request(requests)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'input.json').write_text(json.dumps(row) + '\n')
    os.environ['VLLM_QAT_SPEC_WORK'] = str(output / 'step_work')
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    if sha(Path(vllm.__file__).parent / 'v1/engine/input_processor.py') != INPUT_PROCESSOR_SHA:
        raise ValueError('Native request ID randomization contract changed')
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=12, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, per_request_spec_decode_metrics='detailed',
        scheduler_cls='inference_adk_qat_spec_scheduler.SpecObservedScheduler',
        speculative_config=dict(method='ngram_gpu', num_speculative_tokens=draft_tokens,
                                prompt_lookup_min=2, prompt_lookup_max=5))
    try:
        config = llm.llm_engine.vllm_config
        assert not config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.model_config.dtype == torch.bfloat16
        responses = []
        # Cold128 reproduces V86's stop-tail discrepancy. Cached1/2/17 exercise
        # short length limits in one batch without inventing or extending inputs.
        for caps in ([128], [1, 2, 17]):
            replies = llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in caps],
                [SamplingParams(temperature=0., seed=42, max_tokens=cap) for cap in caps], use_tqdm=False)
            assert len(replies) == len(caps)
            for reply, cap in zip(replies, caps):
                choice = reply.outputs[0]
                tokens = list(choice.token_ids)
                assert reply.prompt_token_ids == row['prompt_token_ids'] and 0 < len(tokens) <= cap
                assert type(reply.num_cached_tokens) is int and choice.finish_reason in ('length', 'stop')
                responses.append(dict(request_id=reply.request_id, prompt_tokens=len(row['prompt_token_ids']),
                    cached_tokens=reply.num_cached_tokens, generated_tokens=len(tokens), cap=cap,
                    output_token_ids=tokens, finish_reason=choice.finish_reason,
                    spec_decode_metrics=choice.spec_decode_metrics.to_dict()
                        if choice.spec_decode_metrics is not None else None))
            (output / 'responses.json').write_text(json.dumps(responses, indent=2) + '\n')
        assert responses[0]['cached_tokens'] == 0 and all(r['cached_tokens'] > 0 for r in responses[1:])
        ledger = coefficients(json.loads((model / 'config.json').read_text()))
        audit = reconcile(output / 'step_work', responses, ledger)
        assert any((r['spec_decode_metrics'] or {}).get('num_spec_steps', 0) for r in responses)
        result = dict(GPU_UUID=visible, requests_sha256=requests_sha, checkpoint_sha256=CHECKPOINT_SHA,
            config_sha256=CONFIG_SHA, capture_type='speculative_useful_position_witness',
            request_id_randomization_source_sha256=INPUT_PROCESSOR_SHA,
            native_runner='V1', async_scheduling=True, num_speculative_tokens=draft_tokens,
            responses=responses, reconciliation=audit,
            scope='Four native greedy/eager calls on one original actor prompt with128/1/2/17 output '
            'caps, including actual prefix cache hits. Reconciles useful query/head FLOPs with native '
            'emitted IDs and cache counts; no ADK accuracy, CUDAgraph, throughput or MFU promotion.')
        (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('requests', type=Path)
    parser.add_argument('requests_sha')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.model, args.requests, args.requests_sha, args.output)

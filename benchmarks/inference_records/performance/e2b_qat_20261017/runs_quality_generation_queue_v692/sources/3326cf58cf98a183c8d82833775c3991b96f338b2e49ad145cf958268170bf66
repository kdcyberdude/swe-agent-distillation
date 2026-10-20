"""Native-M32/query5/native-M32 output witness in one eager MTP4 engine."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_flops import coefficients
from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_mtp_positions_witness import active_view
from inference_adk_qat_prefill_model_witness import CASES
from inference_adk_qat_query5_policy import QUALIFIED_CONTEXT_COUNTS
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request
from inference_adk_qat_spec_witness import INPUT_PROCESSOR_SHA, reconcile

PREFILL_HELPER_SHA = 'd52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'
QUERY5_HELPER_SHA = '78c21971bb934556a536e881c32dce341f852acb7cd6fdc07f1d5a8735414c4b'
SELECTION_SHA = 'a8a703056fb7d1fa82952fbd1dd6969a726b9760aac087ca79fd4e2925d26191'
PHASES = (('M32_before', False), ('query5', True), ('M32_after', False))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def request_groups():
    groups = [[(*case, False) for case in cases] for cases in (CASES[:4], CASES[4:])]
    groups.append([(f'query5_batch_{index:03}', 512, 0., 1., True) for index in range(64)])
    return groups


def compare(phases):
    fields = ('case', 'cap', 'temperature', 'top_p', 'seed', 'ignore_eos', 'prompt_tokens',
              'output_token_ids', 'generated_tokens', 'finish_reason')
    cases = []
    for before, candidate, after in zip(*(phase['responses'] for phase in phases), strict=True):
        native_equal = {key: before[key] == after[key] for key in fields}
        candidate_equal = {key: before[key] == candidate[key] for key in fields}
        cases.append(dict(case=before['case'], native_repeat_equal=native_equal,
            candidate_equal=candidate_equal,
            native_repeat_passed=all(native_equal.values()), candidate_passed=all(candidate_equal.values()),
            cached_tokens_equal=before['cached_tokens'] == candidate['cached_tokens'] == after['cached_tokens']))
    native_passed = all(case['native_repeat_passed'] for case in cases)
    candidate_passed = all(case['candidate_passed'] for case in cases)
    return dict(passed=native_passed and candidate_passed, native_repeat_passed=native_passed,
        candidate_passed=candidate_passed, cases=cases,
        failure_category=None if native_passed and candidate_passed else
            ('native_repeat_unstable' if not native_passed else 'candidate_output_or_stop_difference'))


def worker(capture, reference, output):
    settings = json.loads((reference / 'witness.json').read_text())
    requests = capture / settings['requests_file']
    model, assistant = Path('/model'), reference / 'assistant'
    if (sha(requests) != settings['requests_sha256'] or sha(model / 'config.json') != CONFIG_SHA
            or sha(model / 'model.safetensors') != CHECKPOINT_SHA
            or any(sha(assistant / row['name']) != row['sha256'] for row in settings['assistant_files'])):
        raise ValueError('Original target/input or verified assistant bytes changed')
    row = read_request(requests)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    assert sha(Path(vllm.__file__).parent / 'v1/engine/input_processor.py') == INPUT_PROCESSOR_SHA
    validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir(exist_ok=False)
    os.environ['VLLM_QAT_SPEC_WORK'] = str(output / 'step_work')
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=128, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=True, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        worker_extension_cls='inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension',
        scheduler_cls='inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=4,
            quantization=None, rejection_sample_method='standard'))
    responses, phases = [], []
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert config.model_config.dtype == torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert config.model_config.max_model_len == 32768
        assert config.parallel_config.distributed_executor_backend == 'uni'
        assert llm.collective_rpc('local_attention_policy', timeout=20)[0]['installed']
        for name, enabled in PHASES:
            query_policy = llm.collective_rpc('set_query5_attention_policy', timeout=20, args=(enabled,))[0]
            assert query_policy['installed'] and query_policy['enabled'] == enabled
            assert query_policy['prefill_enabled'] and query_policy['selected_calls'] == 0
            assert query_policy['helper_sha256'] == QUERY5_HELPER_SHA
            assert query_policy['selection_sha256'] == SELECTION_SHA
            assert query_policy['qualified_context_counts'] == list(QUALIFIED_CONTEXT_COUNTS)
            assert llm.reset_prefix_cache()
            llm.collective_rpc('mtp_runtime', timeout=20, args=(True,))
            current = []
            for cases in request_groups():
                params = [SamplingParams(temperature=temp, top_p=p, seed=42, max_tokens=cap,
                    ignore_eos=ignore_eos) for case, cap, temp, p, ignore_eos in cases]
                replies = llm.generate([dict(prompt_token_ids=row['prompt_token_ids']) for _ in cases],
                    params, use_tqdm=False)
                for reply, case, param in zip(replies, cases, params, strict=True):
                    choice = reply.outputs[0]
                    tokens = list(choice.token_ids)
                    assert reply.prompt_token_ids == row['prompt_token_ids'] and 0 < len(tokens) <= param.max_tokens
                    assert all(type(token) is int and token >= 0 for token in tokens)
                    assert choice.finish_reason in ('length', 'stop') and type(reply.num_cached_tokens) is int
                    if param.ignore_eos:
                        assert len(tokens) == 512 and choice.finish_reason == 'length'
                    current.append(dict(phase=name, request_id=reply.request_id, generated_tokens=len(tokens),
                        case=case[0], cap=param.max_tokens, temperature=param.temperature, top_p=param.top_p,
                        seed=param.seed, ignore_eos=param.ignore_eos, prompt_tokens=len(row['prompt_token_ids']),
                        cached_tokens=reply.num_cached_tokens, output_token_ids=tokens, finish_reason=choice.finish_reason))
                write(output / (name + '_responses.json'), current)
            assert len(current) == 69 and current[0]['cached_tokens'] == 0 and current[4]['cached_tokens'] > 0
            runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
            prefill_policy = llm.collective_rpc('prefill_attention_policy', timeout=20)[0]
            query_policy = llm.collective_rpc('query5_attention_policy', timeout=20)[0]
            phase = dict(name=name, enabled=enabled, runtime=runtime, prefill_policy=prefill_policy,
                query5_policy=query_policy, responses=current)
            phases.append(phase)
            responses += current
            write(output / 'phases.json', phases)
            validate_runtime(runtime, draft_tokens=4)
            assert prefill_policy['installed'] and prefill_policy['enabled']
            assert prefill_policy['helper_sha256'] == PREFILL_HELPER_SHA and prefill_policy['selected_calls'] > 0
            assert query_policy['installed'] and query_policy['enabled'] == enabled
            expected_active = enabled and query_policy['capability'] == [12, 0]
            assert (query_policy['selected_calls'] > 0) == expected_active
            selected_counts = {int(count) for count in query_policy['selected_context_counts']}
            assert selected_counts.issubset(QUALIFIED_CONTEXT_COUNTS)
            if expected_active:
                assert 64 in selected_counts
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)
    assert len(phases) == 3 and len(responses) == 207
    comparison = compare(phases)
    write(output / 'comparison.json', comparison)
    source = Path(__file__).parent
    retained = active_view(output / 'step_work', output / 'active_step_work',
        sha(source / 'inference_adk_qat_mtp_scheduler.py'), sha(source / 'inference_adk_qat_spec_scheduler.py'),
        draft_tokens=4)
    ledger = coefficients(json.loads((model / 'config.json').read_text()))
    accounting = reconcile(output / 'active_step_work', responses, ledger)
    assert accounting['completed_requests'] == 207
    result = dict(passed=comparison['passed'], GPU_UUID=visible,
        checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA,
        requests_sha256=settings['requests_sha256'], assistant_revision=settings['assistant_revision'],
        native_runner='V2', async_scheduling=True, draft_tokens=4, max_num_seqs=128, enforce_eager=True,
        phases=phases, comparison=comparison, responses=responses, reconciliation=accounting,
        retained_ledger=retained, committed_positions_qualified=True,
        request_id_randomization_source_sha256=INPUT_PROCESSOR_SHA,
        query5_helper_sha256=QUERY5_HELPER_SHA, selection_sha256=SELECTION_SHA,
        task_accuracy_qualified=False, useful_MFU_qualified=False,
        scope='One native MTP4/QAT/BF16/V2/uni/async/eager engine: M32/native-q5, guarded-q5, '
            'M32/native-q5. M32 stays enabled throughout. Each phase preserves the five original '
            '128/1/2/17greedy and cached temperature.2/top-p.95/seed42 controls, then64concurrent '
            'greedy requests capped512 with ignore_eos solely to hold the diagnostic batch active. '
            'That diagnostic flag is not a serving/actor-policy change. Require actual q5 count64 '
            'selection on5090 and zero selections on4090, native MTP/shared-target dtype checks, '
            'before/after native reproducibility, all candidate IDs/stops, and independent canonical '
            'cache/work accounting for207responses. Cache-hit equality is descriptive. '
            'No DP6/whole-model-graph, ADK throughput, energy/bandwidth, task quality or sustained claim.')
    write(output / 'results.json', result)
    if not result['passed']:
        raise ValueError('M32/query5/M32 output witness failed: ' + str(comparison['failure_category']))
    return result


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

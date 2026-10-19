"""Compare native mixed/full graph modes on the same retained QAT actor input."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_prefill_model_witness import CASES, compare
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA, read_request

GRAPH_SIZES = [1, 2, 4, 8, *range(16, 257, 8)]
MIXED_CASES = [('cached_suffix1', 1, 0., 1.), ('cached_suffix2', 2, 0., 1.),
               ('cached_suffix17', 17, 0., 1.)]
ONE_QUERY_CASE = [('cached_one_query17', 17, 0., 1.)]
MODES = dict(control='FULL_AND_PIECEWISE', candidate='FULL')


def compare_phases(control, candidate, *, expected_modes=None):
    modes = MODES if expected_modes is None else expected_modes
    for value, phase in ((control, 'control'), (candidate, 'candidate')):
        if (value['graph_mode'] != modes[phase] or value['graph_sizes'] != GRAPH_SIZES
                or value['executor_backend'] != 'uni' or value['max_num_seqs'] != 128
                or value['checkpoint_sha256'] != CHECKPOINT_SHA or value['config_sha256'] != CONFIG_SHA
                or value['native_runner'] != 'V2' or not value['async_scheduling']
                or not value['policy']['installed'] or not value['dispatch']['installed']
                or value['GPU_UUID'] != control['GPU_UUID']
                or value['requests_sha256'] != control['requests_sha256']):
            raise ValueError('Actual graph/model/input/native dispatch contract differs')
        rows = value['responses']
        if (len(rows) != len(CASES)+len(MIXED_CASES) or rows[-4]['cached_tokens'] <= 0
                or not any(row['cached_tokens'] == 0 for row in rows[:4])):
            raise ValueError('Require all original and cached mixed cases')
        for row, (name, cap, temp, top_p) in zip(rows[-3:], MIXED_CASES, strict=True):
            ids = row['output_token_ids']
            if (row['case'] != name or row['cap'] != cap or row['temperature'] != temp
                    or row['top_p'] != top_p or row['seed'] != 42
                    or row['prompt_tokens'] != rows[0]['prompt_tokens']+17
                    or not 0 < row['cached_tokens'] <= row['prompt_tokens']
                    or not 0 < len(ids) <= cap or any(type(t) is not int or t < 0 for t in ids)
                    or row['prompt_tokens']+len(ids) > 32768 or row['finish_reason'] not in ('length', 'stop')):
                raise ValueError('Invalid cached mixed request/output contract')
        required = 'PIECEWISE' if phase == 'control' else 'FULL'
        if not any(r['mode'] == required and not r['uniform_decode']
                   and 17 <= r['num_tokens'] <= 256 and r['calls'] > 0 for r in value['dispatch']['records']):
            raise ValueError('The actual small mixed batch did not exercise the requested graph mode')
    result = compare(control['responses'][:5], candidate['responses'][:5])
    equal = [a['output_token_ids'] == b['output_token_ids'] and a['finish_reason'] == b['finish_reason']
             and a['prompt_tokens'] == b['prompt_tokens']
             for a, b in zip(control['responses'][-3:], candidate['responses'][-3:], strict=True)]
    result.update(passed=result['passed'] and all(equal), mixed_emitted_ID_and_stop_equality=equal)
    return result


def phase(capture, reference, output, name, *, mode=None, extension=None, one_query=False):
    settings = json.loads((reference/'witness.json').read_text())
    requests = capture/settings['requests_file']
    model = Path('/model')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (not visible.startswith('GPU-') or ',' in visible or sha(requests) != settings['requests_sha256']
            or sha(model/'config.json') != CONFIG_SHA or sha(model/'model.safetensors') != CHECKPOINT_SHA):
        raise ValueError('Original QAT checkpoint, actor input or admitted GPU changed')
    row = read_request(requests)
    output.mkdir(exist_ok=False)
    import torch
    from vllm import LLM, SamplingParams
    mode = MODES[name] if mode is None else mode
    extension = extension or 'inference_adk_qat_graph_worker.GraphDispatchWorkerExtension'
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=128, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.65, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=False, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        compilation_config=dict(cudagraph_mode=mode, cudagraph_capture_sizes=GRAPH_SIZES,
                                max_cudagraph_capture_size=256),
        worker_extension_cls=extension)
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.speculative_config is None
        assert config.model_config.dtype == torch.bfloat16 and not config.cache_config.kv_sharing_fast_prefill
        assert config.compilation_config.cudagraph_mode.name == mode
        assert config.compilation_config.cudagraph_capture_sizes == GRAPH_SIZES
        validate_device_identity(torch.cuda.get_device_properties(0), visible)
        policy = llm.collective_rpc('local_attention_policy', timeout=20)[0]
        assert policy['installed'] and llm.reset_prefix_cache()
        responses = []
        dispatch_by_batch = []
        llm.collective_rpc('graph_dispatch_policy', timeout=20, args=(True,))
        prompts = row['prompt_token_ids']
        batches = [(CASES[:4], prompts), (CASES[4:], prompts), (MIXED_CASES, prompts+prompts[-17:])]
        if one_query:
            batches.append((ONE_QUERY_CASE, prompts+prompts[-17:][:9]))
        for cases, tokens in batches:
            if cases is MIXED_CASES:
                llm.collective_rpc('graph_dispatch_policy', timeout=20, args=(True,))
            params = [SamplingParams(temperature=temp, top_p=p, seed=42, max_tokens=cap)
                      for case, cap, temp, p in cases]
            replies = llm.generate([dict(prompt_token_ids=tokens) for _ in cases], params, use_tqdm=False)
            for reply, case, param in zip(replies, cases, params, strict=True):
                assert reply.prompt_token_ids == tokens
                choice = reply.outputs[0]
                responses.append(dict(case=case[0], cap=param.max_tokens, temperature=param.temperature,
                    top_p=param.top_p, seed=param.seed, prompt_tokens=len(tokens), cached_tokens=reply.num_cached_tokens,
                    output_token_ids=list(choice.token_ids), finish_reason=choice.finish_reason))
            (output/'responses.json').write_text(json.dumps(responses, indent=2)+'\n')
            dispatch_by_batch.append(dict(cases=[case[0] for case in cases],
                observation=llm.collective_rpc('graph_dispatch_policy', timeout=20)[0]))
            (output/'dispatch_by_batch.json').write_text(json.dumps(dispatch_by_batch, indent=2)+'\n')
        dispatch = llm.collective_rpc('graph_dispatch_policy', timeout=20)[0]
        result = dict(executor_backend='uni', max_num_seqs=128, GPU_UUID=visible,
            engine_core_client=type(llm.llm_engine.engine_core).__name__,
            requests_sha256=settings['requests_sha256'], checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA,
            native_runner='V2', graph_mode=config.compilation_config.cudagraph_mode.name,
            graph_sizes=config.compilation_config.cudagraph_capture_sizes, async_scheduling=config.scheduler_config.async_scheduling,
            policy=policy, dispatch=dispatch, dispatch_by_batch=dispatch_by_batch, responses=responses)
        (output/'phase.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


def worker(capture, reference, output):
    output.mkdir(exist_ok=False)
    for name in MODES:
        subprocess.run([sys.executable, str(Path(__file__)), '--worker', '--phase', name,
            '--capture', str(capture), '--reference', str(reference), '--output', str(output/name)],
            check=True, timeout=175)
    control, candidate = [json.loads((output/name/'phase.json').read_text()) for name in MODES]
    result = compare_phases(control, candidate)
    result.update(GPU_UUID=control['GPU_UUID'], control=control, candidate=candidate,
        scope='Native QAT/BF16/local2D/uni/V2/async32K, same128-sequence ceiling and256-token capture sizes. '
        'Five original-input cold/cached calls plus three cached greedy suffix calls per graph mode. '
        'Suffix is17 tokens copied from the original input, with no reference fix or verifier input. '
        'Observe actual small-mixed native dispatch without changing its result. No physical graph-replay '
        'timeline, DP6/HTTP/tools, task accuracy, sustained performance or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['passed']:
        raise RuntimeError('Native graph modes emitted different IDs/stop reasons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--phase', choices=list(MODES))
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker and args.phase:
        phase(args.capture, args.reference, args.output, args.phase)
    elif args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)

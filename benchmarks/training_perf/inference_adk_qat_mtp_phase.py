"""Bounded full-model MTP4 target/head/proposer phase diagnostic at near32K."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_mtp_phase_readout import admit_capacity
from inference_adk_qat_spec_compatibility import CHECKPOINT_SHA, CONFIG_SHA

COUNT, CAP = 24, 128
SIZES = [1, 2, 4, 8, 16, 24, 32, 64, 80, 120]
INPUT_SHA = '148a1f138fe7fa3cea264da310f52c86c01bb7258cac34d2567186340eb91937'


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def worker(capture, reference, output, *, worker_extension='inference_adk_qat_mtp_phase_worker.MtpPhaseWorkerExtension'):
    settings = json.loads((reference / 'witness.json').read_text())
    data = json.loads((capture / 'input.json').read_text())
    manifest = json.loads((capture / 'manifest.json').read_text())
    tokens = data['prompt_token_ids']
    assert len(tokens) == manifest['input_tokens'] == 31485 and len(tokens) + CAP <= 32768
    assert sha(capture / 'input.json') == INPUT_SHA
    assert manifest['checkpoint_sha256'] == CHECKPOINT_SHA and manifest['config_sha256'] == CONFIG_SHA
    model, assistant = Path('/model'), reference / 'assistant'
    assert sha(model / 'config.json') == CONFIG_SHA and sha(model / 'model.safetensors') == CHECKPOINT_SHA
    assert all(sha(assistant / row['name']) == row['sha256'] for row in settings['assistant_files'])
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    import torch
    from vllm import LLM, SamplingParams
    validate_device_identity(torch.cuda.get_device_properties(0), visible)
    output.mkdir()
    os.environ['VLLM_QAT_SPEC_WORK'] = str(output / 'step_work')
    prompts = [dict(prompt_token_ids=tokens, cache_salt=f'mtp-phase-v442-{i:03}') for i in range(COUNT)]
    write(output / 'input.json', dict(original_input_sha256=sha(capture / 'input.json'),
        dataset=data['dataset'], index=data['index'], prompt_token_ids=tokens,
        cache_salts=[row['cache_salt'] for row in prompts], count=COUNT,
        diagnostic_only=True, forced_continuation_not_task_accuracy=True))
    llm = LLM(model=str(model), dtype='bfloat16', seed=42, tensor_parallel_size=1,
        max_model_len=32768, max_num_seqs=COUNT, max_num_batched_tokens=8192,
        language_model_only=True, gpu_memory_utilization=.8, enable_chunked_prefill=True,
        enable_prefix_caching=True, enforce_eager=False, skip_tokenizer_init=True,
        async_scheduling=True, disable_log_stats=False, distributed_executor_backend='uni',
        compilation_config=dict(cudagraph_capture_sizes=SIZES, max_cudagraph_capture_size=COUNT * 5),
        worker_extension_cls=worker_extension,
        scheduler_cls='inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler',
        speculative_config=dict(method='mtp', model=str(assistant), num_speculative_tokens=4,
            quantization=None, rejection_sample_method='standard'))
    active, phases = False, []
    try:
        config = llm.llm_engine.vllm_config
        assert config.use_v2_model_runner and config.scheduler_config.async_scheduling
        assert not config.cache_config.kv_sharing_fast_prefill
        assert llm.collective_rpc('query5_attention_policy', timeout=20)[0]['installed']
        capacity = llm.collective_rpc('mtp_phase_capacity', timeout=20)[0]
        write(output / 'capacity.json', capacity)
        admit_capacity(capacity['max_concurrency_32768'], COUNT)
        warm = llm.generate(prompts, SamplingParams(temperature=0., max_tokens=1), use_tqdm=False)
        write(output / 'warmup.json', dict(responses=[dict(index=i, request_id=reply.request_id,
            output_token_ids=list(reply.outputs[0].token_ids), prompt_tokens=len(tokens),
            cached_tokens=reply.num_cached_tokens, finish_reason=reply.outputs[0].finish_reason)
            for i, reply in enumerate(warm)]))
        assert len(warm) == COUNT and all(reply.num_cached_tokens == 0 for reply in warm)
        profile = None
        for name in ('native_prime', 'native_before', 'observed', 'native_after'):
            if name == 'observed':
                begin = llm.collective_rpc('begin_mtp_phase_profile', timeout=20)[0]
                active = True
                write(output / 'profile_begin.json', begin)
            start = time.monotonic_ns()
            replies = llm.generate(prompts, SamplingParams(temperature=.2, top_p=.95,
                seed=42, max_tokens=CAP, ignore_eos=True), use_tqdm=False)
            stop = time.monotonic_ns()
            rows = [dict(index=index, request_id=reply.request_id,
                output_token_ids=list(reply.outputs[0].token_ids),
                finish_reason=reply.outputs[0].finish_reason, cached_tokens=reply.num_cached_tokens,
                prompt_tokens=len(reply.prompt_token_ids), original_prompt_matches=reply.prompt_token_ids == tokens)
                for index, reply in enumerate(replies)]
            phases.append(dict(name=name, before_ns=start, after_ns=stop,
                wall_seconds=(stop - start) / 1e9, responses=rows))
            write(output / 'phases.json', phases)
            if name == 'observed':
                profile = llm.collective_rpc('end_mtp_phase_profile', timeout=30)[0]
                active = False
                write(output / 'profile.json', profile)
            assert len(replies) == COUNT
            assert all(row['original_prompt_matches'] and row['cached_tokens'] >= len(tokens) - 512
                and len(row['output_token_ids']) == CAP and row['finish_reason'] == 'length' for row in rows)
        equal = all(a['output_token_ids'] == b['output_token_ids'] == c['output_token_ids']
                    for a, b, c in zip(*(phase['responses'] for phase in phases[1:]), strict=True))
        assert profile is not None and profile['restored'] and profile['physical_pages']['full_prefix_disjoint']
        assert profile['frames'] and all(not row['failed'] for row in profile['frames'])
        runtime = llm.collective_rpc('mtp_runtime', timeout=20)[0]
        validate_runtime(runtime, draft_tokens=4)
        result = dict(passed=equal, GPU_UUID=visible, phases=phases,
            native_observed_native_all_tokens_equal=equal, runtime=runtime,
            attention_policy=llm.collective_rpc('query5_attention_policy', timeout=20)[0],
            profile_sha256=sha(output / 'profile.json'), input_sha256=sha(output / 'input.json'),
            native_spec_metrics=[asdict(metric) for metric in llm.get_metrics() if 'spec_decode' in metric.name],
            configuration=dict(max_model_len=32768, max_num_seqs=COUNT, max_num_batched_tokens=8192,
                gpu_memory_utilization=.8, enforce_eager=False, capture_sizes=SIZES, draft_tokens=4),
            scope='Full native QAT/BF16/MTP4/M32/q5 single5090 diagnostic.24 separate cache salts '
                  'admitted by actual native KV capacity, with a directly captured full-prefix '
                  'physical-page disjointness witness. Original31485 '
                  'controlled-retrieval input. Cold cache warmup, a saved native sampling primer, '
                  'then native/observed/native seeded '
                  'temperature0.2/top-p0.95, forced128token continuations; not natural task stopping. '
                  'GPU events resolve after generation and hooks restore before final native control. '
                  'Cold prefill, cached repeats and forced continuations earn no milestone MFU. '
                  'Phase spans include host submission gaps and main-stream work, not isolated '
                  'kernels or complete multi-stream energy. No serving, quality or sustained claim.')
        write(output / 'results.json', result)
        if not equal:
            raise RuntimeError('Native/observed/native token identity failed; preserve all phases')
    finally:
        if active:
            llm.collective_rpc('end_mtp_phase_profile', timeout=30)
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
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)

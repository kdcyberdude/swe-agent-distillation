"""Actual native head/control -> original-cache ONEPASS model generation."""
import json
from pathlib import Path
import time
from base import write


class CheckedStep:
    def __init__(self, step, expected, native_logits, output, native_seconds_per_token):
        self.step = step
        self.expected = expected
        self.native_logits = native_logits
        self.output = Path(output)
        self.index = 1
        self.seconds = []
        self.launch_sync_seconds = []
        self.native_seconds_per_token = native_seconds_per_token

    def __call__(self, token, position):
        import torch
        started = time.monotonic()
        value = self.step(token, position)
        elapsed = time.monotonic() - started
        if self.index == 1:
            actual = self.step.first_step_logits
            if actual.dtype != torch.bfloat16 or actual.shape != (1, 262144) or not torch.isfinite(actual).all():
                raise ValueError('Finite actual first-step BF16 logits required')
            reference = self.native_logits.double()
            error = actual.double() - reference
            write(self.output / 'first_step_logit_comparison.json', dict(
                native_BF16_mismatches=int((actual.view(torch.int16) != self.native_logits.view(torch.int16)).sum()),
                relative_l2_to_native=(error.norm() / reference.norm()).item(),
                max_error_over_native_rms=(error.abs().max() / reference.square().mean().sqrt()).item(),
                actual_token=value, expected_token=self.expected[self.index],
                scope='Native BF16 logits compared in FP64; not an independent ideal-FP64 model reference or full-quality gate'))
        write(self.output / 'last_actual_step.json', dict(index=self.index, actual_token=value, position=position, qualified=False))
        if self.index >= len(self.expected) or value != self.expected[self.index]:
            write(self.output / 'first_token_mismatch.json', dict(index=self.index, actual_token=value,
                expected_token=self.expected[self.index] if self.index < len(self.expected) else None, position=position))
            raise ValueError('Candidate token prefix differs; stop further model steps')
        if self.index > 1:
            self.seconds.append(elapsed)
            self.launch_sync_seconds.append(self.step.bundle.last_launch_wall_ns/1e9)
        if len(self.seconds) == 8:
            ratio = sum(self.seconds) / 8 / self.native_seconds_per_token
            write(self.output / 'early_speed_screen.json', dict(steps_without_first_trace_export=8,
                candidate_step_seconds=self.seconds, candidate_launch_sync_upper_seconds=self.launch_sync_seconds,
                launch_scope="Host launch and stream synchronization including GPU profiling; excludes Python export, metadata inspection and sampling",
                native_seconds_per_token=self.native_seconds_per_token,
                slowdown_heuristic=ratio, max_slowdown=4., passed=ratio <= 4., speed_qualified=False))
            if ratio > 4.:
                raise ValueError('Candidate clearly slower; stop expensive continuation')
        self.index += 1
        return value

    def close(self):
        self.step.close()


def run(llm, args, data, target):
    from vllm import SamplingParams
    import torch
    from runtime_factory import create_factory
    from driver import run as generate
    spec = args.spec
    output = args.output / 'integration'
    output.mkdir(exist_ok=False)
    request = data['requests'][2]
    write(output / 'native_cap2_request.json', dict(prompt_token_ids=request['prompt_token_ids'],
        sampling=dict(temperature=0.,max_tokens=2,seed=None,logprobs=None)))
    llm.collective_rpc('e2b_head_arm')
    try:
        replies = llm.generate([dict(prompt_token_ids=request['prompt_token_ids'])],
            SamplingParams(temperature=0., max_tokens=2, seed=None, logprobs=None), use_tqdm=False)
    except BaseException:
        try: llm.collective_rpc('e2b_head_take')
        except Exception: pass
        raise
    if len(replies)==1 and len(replies[0].outputs)==1:
        from inference_bench import serialize
        write(output / 'native_cap2_reply.json',dict(actual_prompt_token_ids=list(replies[0].prompt_token_ids),
            stop_reason=replies[0].outputs[0].stop_reason,**serialize(replies[0])))
    heads = llm.collective_rpc('e2b_head_take')
    if len(heads) != 1 or len(replies) != 1 or list(replies[0].prompt_token_ids) != request['prompt_token_ids']:
        raise ValueError('Original cap2 request coverage differs')
    row = replies[0].outputs[0]
    if list(row.token_ids) != target['token_ids'][:2] or replies[0].metrics.is_corrupted or replies[0].metrics.num_preemptions:
        raise ValueError('Native cap2 tokens differ from original target prefix')
    native = heads[0]['logits']
    if len(native) != 2 or any(value.dtype != torch.bfloat16 or value.shape != (1, 262144) or not torch.isfinite(value).all() for value in native):
        raise ValueError('Original finite native BF16 head outputs required')
    torch.save(heads[0], output / 'native_cap2_logits.pt')
    write(output / 'native_cap2.json', dict(token_ids=list(row.token_ids), finish_reason=row.finish_reason,
        stop_reason=row.stop_reason, suppressed_token_ids=heads[0]['suppressed_token_ids'], qualified=False))
    factory_path = Path(spec['factory_spec'])
    factory = create_factory(Path(data['config']['model']) / 'config.json', factory_path,
        spec['source_sha256'][str(factory_path)], 512, torch.cuda.current_stream())
    metrics = target['metrics']
    native_seconds = (metrics['last_token_ts'] - metrics['first_token_ts']) / (len(target['token_ids'])-1)
    if native_seconds <= 0:
        raise ValueError('Actual fresh native decode interval required')
    def checked_factory(raw, identity, first_token):
        if first_token != target['token_ids'][0] or raw['suppressed_token_ids'] != heads[0]['suppressed_token_ids']:
            raise ValueError('Native cap1 first token or original suppression policy differs')
        write(output / 'native_cache_checks.json', raw['cache_checks'])
        torch.save({str(i): {key: raw['symbols'][f'cache.{i}'][key][raw['symbols'][f'cache.{i}']['valid_start']:raw['symbols'][f'cache.{i}']['valid_stop']].cpu()
            for key in ('k', 'v')} for i in range(15)}, output / 'native_prefill_KV.pt')
        return CheckedStep(factory(raw, identity, first_token), target['token_ids'], native[-1], output, native_seconds)
    result = generate(llm, request, spec['raw_state'], Path(data['config']['model']) / 'generation_config.json',
        512, checked_factory, output / 'candidate')
    if result['token_ids'] != target['token_ids'] or result['finish_reason'] != target['finish_reason'] or result['stop_reason'] != target['stop_reason']:
        raise ValueError('Candidate natural output/stopping differs')
    write(output / 'completion.json', dict(passed=True, candidate_tokens=len(result['token_ids']),
        exact_native_target_tokens=True, native_cache_owners=15, full_quality=False,
        persistent_device_token_loop=False, speed_qualified=False))

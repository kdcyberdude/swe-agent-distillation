"""Default-off, request-indexed observation of the unchanged classic sampler.

No graph or B1 fusion binding is installed. Framework imports occur only inside
the root-admitted actor RPC; source preparation and CPU fixtures use no framework.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OBSERVER = HERE / 'e2b_chat_sampler_witness_v1.py'
OBSERVER_SHA = 'a8a7fe3f143a1fefe20fe6cb8298d417cf51658a877c87a73cfd6d75ee73de22'
RUNNER = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
RUNNER_SHA = '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def indexed_observer_source():
    """Only metadata row addressing changes; represented one-row math is exact."""
    raw = OBSERVER.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == OBSERVER_SHA, 'Exact original neutral observer')
    text = raw.decode(); tree = ast.parse(text)
    names = {'raw_penalty_rows', 'observe_step'}
    original = '\n\n'.join(ast.get_source_segment(text, node) for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names)
    seams = [
        ('def raw_penalty_rows(metadata):', 'def raw_penalty_rows(metadata,index=0):'),
        ('torch.as_tensor(getattr(metadata,name))[0]', 'torch.as_tensor(getattr(metadata,name))[index]'),
        ('logprobs_mode,penalty_branch):', 'logprobs_mode,penalty_branch,index=0):'),
        ('metadata=metadata,index=0,', 'metadata=metadata,index=index,'),
        ('capture.row(metadata.temperature,0)', 'capture.row(metadata.temperature,index)'),
        ('capture.row(metadata.top_p,0)', 'capture.row(metadata.top_p,index)'),
        ('capture.row(metadata.top_k,0)', 'capture.row(metadata.top_k,index)'),
        ('metadata.spec_token_ids[0]', 'metadata.spec_token_ids[index]'),
        ('raw_penalty_rows(metadata)', 'raw_penalty_rows(metadata,index)'),
    ]
    changed = original
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique metadata row seam')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'Exact metadata row inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == original, 'Whole extracted observer inverse')
    return changed, original, seams


def row_bindings(runner, metadata, states):
    batch = runner.input_batch; rows = list(batch.req_ids)
    require(1 <= len(rows) == batch.num_reqs <= 2 and len(set(rows)) == len(rows), 'Only one/two distinct actual rows')
    require(batch.req_id_to_index == {name: i for i, name in enumerate(rows)}, 'Actual request-to-row map')
    require(set(metadata.generators) == set(range(len(rows))), 'Every actual row has its native seeded generator')
    bound = []
    for index, internal in enumerate(rows):
        matching = [state for external, state in states.items()
            if re.fullmatch(re.escape(external) + r'-[0-9a-f]{8}', internal)]
        require(len(matching) == 1, 'Actual internal ID joins one admitted original request')
        state = matching[0]; req = runner.requests[internal]
        require(state.get('internal_request_id') in (None, internal) and req.req_id == internal, 'Stable internal request identity')
        require(ids_sha(req.prompt_token_ids) == state['prompt_ids_sha256'], 'Original per-request prompt IDs')
        require(req.sampling_params.seed == state['seed'] and metadata.generators[index] is req.generator
            and req.generator.initial_seed() == state['seed'], 'Native generator follows request through row moves')
        actual = req.lora_request
        require(actual is not None and actual.lora_int_id == 1 and actual.lora_name == state['lora_alias']
            and str(Path(actual.lora_path).resolve()) == state['lora_directory'], 'Original current adapter slot/alias/path')
        computed = int(batch.num_computed_tokens_cpu[index]); optimistic = int(runner.optimistic_seq_lens_cpu[index])
        tokens = int(req.num_tokens); discarded = bool(runner.discard_request_mask.np[index])
        require(0 <= computed < optimistic <= tokens and discarded == (optimistic < tokens), 'Exact native per-row commitment mask')
        state['internal_request_id'] = internal
        bound.append((state, req, dict(request_id=internal, row_index=index, num_computed_tokens=computed,
            optimistic_seq_len=optimistic, request_num_tokens=tokens, discard=discarded,
            decode=computed >= len(req.prompt_token_ids), source=str(RUNNER), source_sha256=RUNNER_SHA)))
    return bound


def rng_record(generator):
    state = generator.get_state()
    require(str(state.device) == 'cpu' and str(state.dtype) == 'torch.uint8' and state.numel() > 0,
        'Native generator byte state')
    return dict(initial_seed=generator.initial_seed(), state_bytes=state.numel(),
        state_sha256=hashlib.sha256(memoryview(state.numpy())).hexdigest())


def build_extension(base, observe_step, tensor_sha):
    """Explicit collaborators let CPU proofs test mappings without fake GPU math."""
    class NativeM2Witness(base):
        def e2b_native_m2_head(self):
            fields = self.e2b_cycle_runtime_witness_v1()
            runner = self.model_runner; config = self.vllm_config
            require(config.scheduler_config.max_num_seqs == 6 and config.scheduler_config.max_num_batched_tokens == 4096
                and getattr(runner, '_e2b_expand_binding', None) is None, 'Original scheduler capacity/native backend')
            groups = []
            for group in runner.kv_cache_config.kv_cache_groups:
                spec = group.kv_cache_spec
                groups.append(dict(layer_names=list(group.layer_names), spec_type=type(spec).__name__,
                    block_size=spec.block_size, page_size_bytes=spec.page_size_bytes,
                    maximum_bytes_per_request=spec.max_memory_usage_bytes(config)))
            require(runner.kv_cache_config.num_blocks > 0 and groups and len(runner.shared_kv_cache_layers) == 20,
                'Actual nonempty original shared-KV allocated pool')
            fields['native_M2'] = dict(provider_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                max_num_seqs=6, max_num_batched_tokens=4096, KV_num_blocks=runner.kv_cache_config.num_blocks,
                KV_groups=groups, shared_KV_aliases=dict(runner.shared_kv_cache_layers),
                capacity_qualified=False, scope='Native allocated group descriptors; pooled padding/free-capacity admission remains a separate fresh root gate')
            return fields

        def e2b_begin_m2_distribution_witness(self, requests):
            require(not hasattr(self, '_e2b_m2_arm') and not hasattr(self, '_e2b_density_arm'), 'No overlapping witness owner')
            require(not self.vllm_config.use_v2_model_runner and not self.vllm_config.speculative_config
                and not self.model_runner.use_async_scheduling and self.vllm_config.model_config.enforce_eager,
                'Explicit original synchronous eager classic native cohort')
            require(getattr(self.model_runner, '_e2b_expand_binding', None) is None, 'Native M2 excludes B1 binding')
            require(len(requests) == 2 and [r['K6_index'] for r in requests] == [0, 1], 'Exact original K6 indices0/1')
            states = {}
            for spec in requests:
                external = spec['external_request_id']
                require(re.fullmatch(r'chatcmpl-e2b-[0-9a-f]{32}', external) is not None and external not in states,
                    'Distinct original external request IDs')
                require(spec['seed'] == 731731 + spec['K6_index'] and spec['max_steps'] == 512
                    and len(spec['prompt_ids_sha256']) == 64, 'Original per-request seed/prompt/token budget')
                states[external] = dict(spec, steps=[], discarded_prefill_steps=[])
            runner = self.model_runner; sampler = runner.sampler; topk = sampler.topk_topp_sampler
            frame = dict(states=states, calls=[], raw=None, topk=None, penalty=None,
                forward=sampler.forward, topk_forward=topk.forward, penalty_forward=sampler.apply_penalties)

            def topk_forward(logits, generators, k, p):
                require(frame['raw'] is not None and frame['topk'] is None, 'One native TopKTopP call')
                frame['topk'] = dict(logits=logits.detach().clone(), k=k, p=p)
                return frame['topk_forward'](logits, generators, k, p)

            def penalty_forward(logits, metadata, output_token_ids):
                require(frame['raw'] is not None and frame['penalty'] is None, 'One native penalty call')
                before = [tensor_sha(logits[i:i+1]) for i in range(logits.shape[0])]
                result = frame['penalty_forward'](logits, metadata, output_token_ids)
                frame['penalty'] = [dict(called=True, no_penalties=bool(metadata.no_penalties),
                    returned_same_tensor=result is logits, before_sha256=old,
                    after_sha256=tensor_sha(result[i:i+1])) for i, old in enumerate(before)]
                return result

            def forward(logits, sampling_metadata, predict_bonus_token=False, logprobs_mode_override=None):
                require(logits.is_cuda and logits.device == self.device and logits.shape[1] == 262144
                    and not predict_bonus_token, 'Actual resident original vocabulary/non-speculative logits')
                bound = row_bindings(runner, sampling_metadata, states)
                require(logits.shape[0] == len(bound), 'Logit rows match actual request map')
                for state, req, commit in bound:
                    require(len(state['steps']) < 512 and (not commit['discard'] or len(state['discarded_prefill_steps']) < 32),
                        'Per-request committed/discarded observer bounds')
                before = [rng_record(sampling_metadata.generators[i]) for i in range(len(bound))]
                frame['raw'] = logits.detach().float().clone(); frame['topk'] = None; frame['penalty'] = None
                try:
                    output = frame['forward'](logits, sampling_metadata, predict_bonus_token, logprobs_mode_override)
                    require(frame['topk'] is not None and frame['penalty'] is not None
                        and tuple(output.sampled_token_ids.shape) == (len(bound), 1), 'All actual native sampling stages')
                    require([c for _, _, c in row_bindings(runner, sampling_metadata, states)] == [c for _, _, c in bound],
                        'Native commitment mapping unchanged during sampler')
                    scores = output.logprobs_tensors
                    require(scores is not None, 'Original native raw logprobs')
                    after = [rng_record(sampling_metadata.generators[i]) for i in range(len(bound))]
                    for index, (state, req, commit) in enumerate(bound):
                        token = int(output.sampled_token_ids[index, 0])
                        require(int(scores.logprob_token_ids[index, 0]) == token, 'Per-row native selected score/token')
                        step = observe_step(params=req.sampling_params, metadata=sampling_metadata,
                            raw_logits=frame['raw'][index:index+1], topk_input=frame['topk']['logits'][index:index+1],
                            k=frame['topk']['k'], p=frame['topk']['p'], sampled_id=token,
                            raw_logprob=float(scores.logprobs[index, 0]), logprobs_mode=logprobs_mode_override or sampler.logprobs_mode,
                            penalty_branch=frame['penalty'][index], index=index)
                        require(step['passed'], 'Original neutral per-request actual density')
                        step.update(engine_request_id=req.req_id, external_engine_request_id=state['external_request_id'],
                            actual_sampling_seed=state['seed'], lora_alias=state['lora_alias'], lora_id=1,
                            prompt_ids_sha256=state['prompt_ids_sha256'], commit_observation=commit,
                            sampler_call_index=len(state['steps']) + len(state['discarded_prefill_steps']),
                            batch_call_index=len(frame['calls']), RNG_before=before[index], RNG_after=after[index],
                            action_index=None if commit['discard'] else len(state['steps']))
                        state['discarded_prefill_steps' if commit['discard'] else 'steps'].append(step)
                    frame['calls'].append(dict(index=len(frame['calls']), rows=[c for _, _, c in bound],
                        native_sampler_called_once=True, generator_scope='Before/after native sampler; native discarded-row rewind occurs later in unchanged runner'))
                    return output
                finally:
                    frame['raw'] = None; frame['topk'] = None; frame['penalty'] = None

            sampler.forward = forward; topk.forward = topk_forward; sampler.apply_penalties = penalty_forward
            self._e2b_m2_arm = frame
            return dict(armed=True, worker_pid=os.getpid(), request_ids=list(states), max_requests=2)

        def e2b_take_m2_distribution_witness(self, request_ids):
            require(hasattr(self, '_e2b_m2_arm'), 'Native M2 witness armed')
            frame = self._e2b_m2_arm
            require(request_ids == list(frame['states']), 'Exact two-request collection owner')
            runner = self.model_runner
            runner.sampler.forward = frame['forward']; runner.sampler.topk_topp_sampler.forward = frame['topk_forward']
            runner.sampler.apply_penalties = frame['penalty_forward']; del self._e2b_m2_arm
            return dict(schema='e2b_original_K6_native_M2_distribution_witness_v1', worker_pid=os.getpid(),
                requests=list(frame['states'].values()), calls=frame['calls'], restored=True,
                provider_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                original_observer_sha256=OBSERVER_SHA, native_runner_sha256=RUNNER_SHA,
                actual_simultaneous_committed_decode=any(len(c['rows']) == 2 and all(r['decode'] and not r['discard'] for r in c['rows']) for c in frame['calls']),
                native_sampler_arithmetic_changed=False, B1_fusion_installed=False,
                whole_cycle=False, quality_qualified=False, observer_performance_comparator=False)
    return NativeM2Witness


def runtime_extension():
    """Called only by a separately reviewed fresh private actor bootstrap."""
    require(os.environ.get('E2B_NATIVE_M2_ADMITTED') == '1', 'Default-off explicit fresh root actor opt-in')
    require(hashlib.sha256(RUNNER.read_bytes()).hexdigest() == RUNNER_SHA, 'Exact native runner source')
    import e2b_chat_sampler_witness_v1 as original
    from e2b_cycle_runtime_witness_v1 import CycleWitness
    require(Path(original.__file__).resolve() == OBSERVER, 'Exact original observer module')
    source, _, _ = indexed_observer_source(); namespace = dict(vars(original))
    exec(compile(source, str(OBSERVER) + ':request-indexed-metadata-only', 'exec'), namespace)
    return build_extension(CycleWitness, namespace['observe_step'], original.tensor_sha)


if __name__ == '__main__':
    print(json.dumps(dict(status='DEFAULT_OFF_NATIVE_M2_SOURCE_PROVIDER', GPU_calls=0)))

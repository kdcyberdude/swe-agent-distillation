def run(path):
    manifest, evidence, segments = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    output = Path(path).resolve().parent
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read_json(output / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission.get('manifest_sha256') == digest(path), 'Root admission missing')
    deadline = time.monotonic() + 30
    while not (output / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    FunctionType(original.original_owner_gate.__code__, {**original.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(manifest, read_json(output / 'parent_owned_v1.json'))
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    prior = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]), 'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0, 'optimizer_admission': False, 'policy_numerical_qualified': False, 'historical_scores_used': False, 'actual_eager_evidence': manifest['actual_eager_evidence'], 'thresholds_unchanged': cases.THRESHOLDS, 'head_chunk_size': 128, 'allow_bf16_reduced_precision_reduction': False}
    atomic_new_json(output / f'rank_{rank}_started.json', metadata)
    try:
        policy = make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        atomic_new_json(output / f'rank_{rank}_model_loaded.json', {**metadata, 'elapsed_seconds': time.monotonic() - started})
        results, saved, all_actual, all_expected = ([], [], [], [])
        with torch.no_grad():
            phases = {}
            for phase, mode in ARMS:
                set_norm_arm(policy, mode)
                results, saved, all_actual, all_expected = ([], [], [], [])
                for case, joined in zip(segments, evidence['requests']):
                    ids = torch.tensor(case['prompt'] + case['generated'], device='cuda', dtype=torch.long)
                    positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
                    hidden = policy(ids[None]).squeeze(0)
                    actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions, chunk_size=128, softcap=policy.config.final_logit_softcapping).tolist()
                    heads = []
                    for capture in joined['captures']:
                        index = capture['action_index']
                        actor = read_json(capture['record']['path'])
                        row = hidden[len(case['prompt']) + index - 1:len(case['prompt']) + index]
                        logits = policy.lm_head(row)[0]
                        cap = policy.config.final_logit_softcapping
                        capped = logits if cap is None else torch.tanh(logits / cap) * cap
                        log_probs = torch.log_softmax(capped.float(), dim=-1)
                        actual_token, watched_token = (case['generated'][index], actor['target_token_id'])
                        require(abs(float(log_probs[actual_token]) - actual[index]) <= 2e-05, 'Selected actual token head audit differs')
                        actor_hidden = torch.load(capture['hidden']['path'], map_location='cpu', weights_only=True)['hidden_row']
                        own_hidden = row.detach().to('cpu', copy=True)
                        delta = (own_hidden.float() - actor_hidden.float()).abs()
                        saved.append({'segment_index': case['segment_index'], 'action_index': index, 'actual_sampled_token': actual_token, 'watched_historical_token': watched_token, 'query_position': len(case['prompt']) + index - 1, 'native_request_id': case['native_request_id'], 'hidden_row': own_hidden, 'actor_hidden': capture['hidden']})
                        heads.append({'action_index': index, 'actual_sampled_token': actual_token, 'actor_sampled_raw_score': case['server_scores'][index], 'learner_sampled_raw_score': actual[index], 'watched_historical_token': watched_token, 'historical_prefix_equal': actor['historical_prefix_equal'], 'learner_watched_pre_softcap': float(logits[watched_token].float()), 'learner_watched_post_softcap': float(capped[watched_token].float()), 'learner_FP32_logsumexp': float(torch.logsumexp(capped.float(), dim=-1)), 'learner_watched_raw_logprob': float(log_probs[watched_token]), 'actual_actor_capture': capture, 'hidden_changed_values': int((delta != 0).sum()), 'hidden_mean_abs': float(delta.mean()), 'hidden_max_abs': float(delta.max())})
                        del logits, capped, log_probs, actor_hidden, own_hidden, delta, row
                    result = {key: case[key] for key in ('segment_index', 'native_request_id', 'external_request_id', 'native_finish_reason', 'http_finish_reason', 'stop_reason')}
                    result.update(prompt_tokens=len(case['prompt']), action_tokens=len(case['generated']), combined_tokens=len(ids), learner_scores=actual, actor_raw_scores=case['server_scores'], parity=cases.parity_metrics(actual, case['server_scores']), heads=heads)
                    results.append(result)
                    all_actual.extend(actual)
                    all_expected.extend(case['server_scores'])
                    atomic_new_json(output / f'rank_{rank}_{phase}_request_{case['segment_index']}.json', {**metadata, **result})
                    del hidden, ids, positions
                hidden_path = output / f'rank_{rank}_{phase}_selected_hidden_rows.pt'
                with hidden_path.open('xb') as stream:
                    torch.save({'kind': 'fresh_eager_norm_pair_learner_rows_v4', 'phase': phase, 'rows': saved}, stream)
                phases[phase] = {'requests': results, 'all_action_parity': cases.parity_metrics(all_actual, all_expected), 'all_request_gates_passed': all((row['parity']['fixed_gate_passed'] for row in results)), 'selected_hidden_rows': binding.linked(hidden_path), 'native_backend': native.cache_readout(), 'literal_norm_readout': literal.norm_readout(), 'eager_norm_readout': eager.norm_readout()}
        atomic_new_json(output / f'rank_{rank}_result.json', {**metadata, 'status': 'actor93_eager_actual_norm_pair_world3_replay_v4_complete', 'phases': phases, 'all_request_gates_passed': all((p['all_request_gates_passed'] for p in phases.values())), 'native_backend': native.cache_readout(), 'model_loads': 1, 'elapsed_seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank), 'scope': 'One native22 bounded CPU/GPU cache load; fresh eager actual191actions scored in Torch421, literal421 and actual eager C RMS421 phases. Head128/False/fixed.02/.1, three actual sampled/watched headrows each. No historicalK6 qualification or optimizer admission.'})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior
        dist.destroy_process_group()

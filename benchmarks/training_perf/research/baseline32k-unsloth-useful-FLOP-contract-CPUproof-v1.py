#!/usr/bin/env python3
"""Default-off, stdlib-only proof of a source-bound GRPO matrix-work ledger.

No runtime observer, tensor access, framework import, or dispatch is performed.
"""
import argparse
import ast
import bisect
import collections
import datetime
import hashlib
import json
import math
import pathlib
import resource
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
H = ROOT / 'benchmarks/training_perf/research'
B = ROOT / 'benchmarks/results/training_perf'
TRAINER = B / 'unsloth103-trainer-resume-source-v1/UnslothGRPOTrainer.py'
GEMMA = B / 'unsloth-large-package-source-v1/transformers/models/gemma4/modeling_gemma4.py'
PASS_TAGS = {'rollout_prefill', 'rollout_decode', 'reference_scoring', 'old_policy_scoring',
             'current_scoring', 'learner_primal', 'learner_vjp', 'checkpoint_replay', 'cached_reuse'}
ZERO_PASSES = {'checkpoint_replay', 'cached_reuse'}
REQUIRED = ('source_geometry', 'pass_identity', 'required_rows', 'cache_history',
            'mask_provenance', 'actual_compute_device', 'completed_native_call')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    before = path.stat()
    require(before.st_size <= 1024 * 1024, 'Source/compact metadata cap')
    data = path.read_bytes()
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            'Stable source/metadata required')
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def node_hash(node):
    return digest(ast.dump(node, include_attributes=False).encode())


def inventory(config):
    """Text-path shape inventory only; executing modules/active LoRA need witnesses."""
    c = config.get('text_config', config)
    require(c['enable_moe_block'] is False, 'MoE needs its own executed-expert ledger')
    hidden, layers, shared = c['hidden_size'], c['num_hidden_layers'], c['num_kv_shared_layers']
    require(len(c['layer_types']) == layers, 'Exact layer types required')
    projections, attention, ple = [], [], []
    for layer, kind in enumerate(c['layer_types']):
        local = kind == 'sliding_attention'
        dim = c['head_dim'] if local else (c['global_head_dim'] or c['head_dim'])
        alternative = c['attention_k_eq_v'] and not local
        kvheads = c['num_global_key_value_heads'] if alternative else c['num_key_value_heads']
        heads = c['num_attention_heads']
        borrowed = layer >= layers - shared >= 0
        attention.append(dict(layer=layer, query_heads=heads, KV_heads=kvheads, dim=dim,
                              window=c['sliding_window'] if local else None, borrowed_KV=borrowed))
        shapes = {'q_proj': (hidden, heads * dim), 'o_proj': (heads * dim, hidden)}
        if not borrowed:
            shapes['k_proj'] = (hidden, kvheads * dim)
            if not alternative:
                shapes['v_proj'] = (hidden, kvheads * dim)
        wide = c['use_double_wide_mlp'] and layer >= layers - shared > 0
        intermediate = c['intermediate_size'] * (2 if wide else 1)
        shapes.update(gate_proj=(hidden, intermediate), up_proj=(hidden, intermediate),
                      down_proj=(intermediate, hidden))
        projections.extend(dict(layer=layer, name=name, K=k, N=n) for name, (k, n) in shapes.items())
        per_layer = c['hidden_size_per_layer_input']
        if per_layer:
            ple.extend([(hidden, per_layer), (per_layer, hidden)])
    if c['hidden_size_per_layer_input']:
        ple.append((hidden, layers * c['hidden_size_per_layer_input']))
    return dict(projections=projections, attention=attention, frozen_PLE_linears=ple,
                head=(hidden, c['vocab_size']), embedding_lookup_dense_GEMMs=0)


def generation_span(prompt_mask, returned_completion, stop_ids, *, mask_truncated):
    """Pure returned-ID fixture arithmetic. Runtime token/row joins remain required."""
    require(prompt_mask and all(x in (0, 1) for x in prompt_mask), 'Actual prompt mask required')
    require(returned_completion and stop_ids, 'Returned completion and effective STOP IDs required')
    prompt = sum(prompt_mask)
    require(prompt > 0, 'Nonempty prompt')
    first = next((i for i, token in enumerate(returned_completion) if token in stop_ids), None)
    emitted = len(returned_completion) if first is None else first + 1
    return dict(prompt_active=prompt, generated_slots=len(returned_completion),
                emitted_inclusive_first_STOP=emitted, stopped=first is not None,
                discarded_after_STOP=len(returned_completion) - emitted,
                learner_completion_mask_tokens=0 if first is None and mask_truncated else emitted,
                autoregressive_required_body_queries=prompt + emitted - 1,
                sampling_head_required_predictor_rows=emitted,
                scope='Ordinary single-turn dense-logical fixture; actual cache positions and learner/tool masks override counts.')


def linear(rows, k, n, *, phase, input_vjp=False, rank=0, adapter_active=False,
           train_A=False, train_B=False):
    require(all(type(x) is int and x >= 0 for x in (rows, k, n, rank)) and k > 0 and n > 0,
            'Represented nonnegative rows and positive matrix dimensions')
    require(phase in ('FW', 'VJP'), 'Actual FW or input/adapter VJP required')
    # Current base/head weights are frozen: no dense weight VJP term.
    if phase == 'FW':
        return 2 * rows * k * n + (2 * rows * rank * (k + n) if adapter_active else 0)
    base = 2 * rows * k * n if input_vjp else 0
    if not adapter_active:
        return base
    # dB, dLow, dA, dX; do not attach a dense 6N multiplier to frozen base.
    return base + 2 * rows * rank * (
        n * (int(train_B) + int(train_A or input_vjp)) + k * (int(train_A) + int(input_vjp)))


def allowed_pairs(queries, keys, window, *, predicate_verified):
    if predicate_verified is not True:
        return None
    require(queries == sorted(set(queries)) and keys == sorted(set(keys))
            and all(type(x) is int and x >= 0 for x in queries + keys), 'Actual unique logical positions')
    require(window is None or type(window) is int and window > 0, 'Actual window')
    return sum(bisect.bisect_right(keys, q) - (bisect.bisect_right(keys, q - window) if window else 0)
               for q in queries)


def attention(pairs, heads, dim, *, phase, dQ=False, dK=False, dV=False):
    if pairs is None:
        return None
    require(type(pairs) is int and pairs >= 0 and heads > 0 and dim > 0, 'Actual attention geometry')
    require(phase in ('FW', 'VJP'), 'Actual attention phase')
    contractions = 2 if phase == 'FW' else int(dQ or dK) + int(dQ) + int(dK) + int(dV)
    return 2 * heads * dim * pairs * contractions


def count_event(event):
    """No credit from parameter placement, padded slots, schedules, or host wall."""
    if event.get('pass') not in PASS_TAGS:
        return None, ['pass_identity']
    missing = [field for field in REQUIRED if event.get('witness', {}).get(field) is not True]
    if missing:
        return None, missing
    require(type(event.get('gpu')) is int and event['gpu'] in range(6), 'Actual compute GPU0..5')
    if event['pass'] in ZERO_PASSES:
        return 0, []
    rows = event.get('useful_rows')
    require(type(rows) is int and 0 <= rows <= event['physical_rows'], 'Joined required rows exclude padding/ended rows')
    kind = event['operation']
    if kind == 'frozen_linear':
        return linear(rows, **event['geometry']), []
    if kind == 'attention':
        geometry = dict(event['geometry'])
        queries, keys, window = geometry.pop('queries'), geometry.pop('keys'), geometry.pop('window')
        require(len(queries) == rows, 'Attention useful queries match row ledger')
        pairs = allowed_pairs(queries, keys, window, predicate_verified=True)
        return attention(pairs, **geometry), []
    require(kind in ('selected_logprob_loss_VJP', 'saved_logprob_gradient_return', 'embedding_lookup'),
            'Source-proven operation kind required')
    return 0, []  # Dense matrix+attention metric; pointwise/lookup costs separately excluded.


def count_ledger(events):
    known, gaps, seen, per_gpu = 0, [], set(), collections.Counter()
    for event in events:
        key = event.get('work_key')
        if not isinstance(key, str) or not key or key in seen:
            gaps.append(dict(work_key=key, missing=['unique_policy_sample_pass_layer_operation_query_identity']))
            continue
        seen.add(key)
        value, missing = count_event(event)
        if value is None:
            gaps.append(dict(work_key=key, missing=missing))
        else:
            known += value
            per_gpu[event['gpu']] += value
    return dict(known_useful_matrix_attention_subtotal=known,
                useful_matrix_attention_FLOPs=None if gaps else known, per_GPU_known_subtotal=dict(per_gpu),
                gaps=gaps, all_math_FLOPs=None, actual_runtime_qualified=False)


def prove():
    started = time.monotonic()
    pins, raw = {}, {}
    paths = [TRAINER, GEMMA, H / 'baseline32k-unsloth-E2B-official-sidecars-v1/config.json',
             B / 'unsloth-large-QAT-model-metadata-v2/config.json',
             B / 'unsloth-large-QAT-model-metadata-v2/model.safetensors.header.json',
             H / 'baseline32k-unsloth-E2B-parallel-readout-v8.json',
             H / 'baseline32k-unsloth-large-parallel-readout-v12.json',
             H / 'baseline32k-inference600-observer-v1.py', H / 'baseline32k-SFT600-observer-v1.py',
             H / 'baseline32k-large-SFT600-observer-query600-binding-v1.py',
             H / 'baseline32k-unsloth-measurement-accounting-audit-v1.json',
             H / 'baseline32k-unsloth-GRPO32K-observer-contract-v1.json',
             H / 'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v8.py',
             H / 'baseline32k-unsloth-large-GRPO32K-sharded-worker-v9.py']
    for path in paths:
        raw[str(path)] = read(path)
        pins[str(path)] = dict(sha256=digest(raw[str(path)]), bytes=len(raw[str(path)]))
    require(pins[str(TRAINER)]['sha256'] == '2a8bb6002dc50d9dba4a51f0766a2d89e0856090a7bcf8468f75a325d6f96c57', 'Pinned generated trainer')
    checks = []
    def check(name, condition):
        require(condition, name)
        checks.append(name)
    tree = ast.parse(raw[str(TRAINER)])
    names = {x.name: x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    expected = {'UnslothEfficientGRPO': 'b3bc89fb1de943412a5e81d78818e66b292bd02d34af55c129915ec763bf1985',
                'grpo_compute_loss': '9fbc414ca596a63bd9b491ec041c91e8112a5243c1ebab94388ab5be8bcea12b',
                'chunked_hidden_states_selective_log_softmax': '9f6bff6228a6dc59258ba1f3c5003dd8a30dffe6ecabd0100ec709536094f53b'}
    for name, sha in expected.items():
        check('actual_AST_' + name, node_hash(names[name]) == sha)
    check('loss_functional_has_no_head_GEMM', not any(isinstance(x, ast.MatMult) for name in
          ('grpo_compute_loss', 'UnslothEfficientGRPO') for x in ast.walk(names[name])))
    check('head_helper_one_matmul_statement', sum(isinstance(x, ast.MatMult) for x in
          ast.walk(names['chunked_hidden_states_selective_log_softmax'])) == 1)
    configs = [json.loads(raw[str(path)]) for path in paths[2:4]]
    small, large = map(inventory, configs)
    check('E2B_text_projection_inventory205', len(small['projections']) == 205)
    check('E2B_shared_tail_no_KV_projections', all(p['name'] not in ('k_proj', 'v_proj')
          for p in small['projections'] if p['layer'] >= 15))
    check('E2B_PLE71_linears_not_embedding_table_scan', len(small['frozen_PLE_linears']) == 71
          and small['embedding_lookup_dense_GEMMs'] == 0)
    check('large_projection_inventory410_and_no_PLE', len(large['projections']) == 410 and not large['frozen_PLE_linears'])
    header = json.loads(raw[str(paths[4])])
    for p in large['projections']:
        family = 'self_attn' if p['name'] in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'
        key = f"model.language_model.layers.{p['layer']}.{family}.{p['name']}.weight_packed"
        check('packed_header_' + key, header[key]['dtype'] == 'I32' and header[key]['shape'] == [p['N'], p['K'] // 8])
    large_lora = sum(32 * (p['K'] + p['N']) for p in large['projections'])
    check('large_r32_active_text_projection_elements244858880', large_lora == 244858880)
    for stop in (1, 106, 50):
        span = generation_span([0, 1, 1], [8, stop, 0, 0], (1, 106, 50), mask_truncated=True)
        check('first_STOP_inclusive_' + str(stop), span['emitted_inclusive_first_STOP'] == 2
              and span['sampling_head_required_predictor_rows'] == 2
              and span['autoregressive_required_body_queries'] == 3)
    check('STOP_PAD_overlap_first_not_last', generation_span([1], [1, 1, 1], (1,), mask_truncated=True)['emitted_inclusive_first_STOP'] == 1)
    check('truncated_loss_zero_rollout_still_returned', generation_span([1, 1], [8, 9], (1,), mask_truncated=True)['learner_completion_mask_tokens'] == 0)
    check('head_FW_VJP4_not6', linear(7, 1536, 262144, phase='FW') +
          linear(7, 1536, 262144, phase='VJP', input_vjp=True) == 4 * 7 * 1536 * 262144)
    check('chunk_partitions_no_extra_head_credit', sum(linear(m, 13, 31, phase='FW') for m in (2, 3, 2)) == linear(7, 13, 31, phase='FW'))
    check('base_frozen_has_no_weight_VJP', linear(7, 13, 31, phase='VJP') == 0)
    check('LoRA_FW_plus_all_VJPs6_only_adapter', linear(7, 13, 31, phase='FW', rank=4, adapter_active=True) +
          linear(7, 13, 31, phase='VJP', input_vjp=True, rank=4, adapter_active=True, train_A=True, train_B=True)
          == 4 * 7 * 13 * 31 + 6 * 7 * 4 * (13 + 31))
    check('reference_disabled_adapter_zero_LoRA', linear(7, 13, 31, phase='FW', rank=4) == 2 * 7 * 13 * 31)
    check('local_cache_pairs_not_dense_Tsquare', allowed_pairs([5], list(range(6)), 3, predicate_verified=True) == 3)
    check('global_retained_keys_attended', allowed_pairs([5], [0, 2, 5], None, predicate_verified=True) == 3)
    check('mask_unknown_stays_unknown', allowed_pairs([5], list(range(6)), 3, predicate_verified=False) is None)
    check('attention_full_VJP8_vs_q_only4', attention(3, 8, 256, phase='VJP', dQ=True, dK=True, dV=True) == 8 * 8 * 256 * 3
          and attention(3, 8, 256, phase='VJP', dQ=True) == 4 * 8 * 256 * 3)
    event = dict(work_key='epoch1:sample1:learner:layer0:q:FW:q0-1', gpu=3,
                 physical_rows=8, useful_rows=2, operation='frozen_linear',
                 geometry=dict(k=13, n=31, phase='FW'), witness={x: True for x in REQUIRED})
    event['pass'] = 'learner_primal'
    value, _ = count_event(event)
    check('padded_slots_not_credited', value == 2 * 2 * 13 * 31)
    for missing in REQUIRED:
        bad = {**event, 'witness': {**event['witness'], missing: False}}
        check('missing_' + missing + '_UNKNOWN', count_event(bad)[0] is None)
    for tag in ZERO_PASSES:
        check(tag + '_zero_credit', count_event({**event, 'pass': tag})[0] == 0)
    for kind in ('selected_logprob_loss_VJP', 'saved_logprob_gradient_return', 'embedding_lookup'):
        check(kind + '_no_dense_credit', count_event({**event, 'operation': kind})[0] == 0)
    check('duplicate_work_identity_UNKNOWN', count_ledger([event, event])['useful_matrix_attention_FLOPs'] is None)
    check('no_parameter_placement_FLOPs', count_ledger([{**event, 'witness': {}}])['useful_matrix_attention_FLOPs'] is None)
    # Reuse the actual scalar minute leaf; no imports of runtime observer code.
    reader_tree = ast.parse(raw[str(paths[7])])
    reader_node = next(x for x in reader_tree.body if isinstance(x, ast.ClassDef) and x.name == 'MinuteFlops')
    peaks = next(x.value for x in reader_tree.body if isinstance(x, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'BF16_TFLOPS' for t in x.targets))
    ns = dict(math=math, require=require, BF16_TFLOPS=ast.literal_eval(peaks))
    exec(compile(ast.Module(body=[reader_node], type_ignores=[]), str(paths[7]), 'exec'), ns)
    reader = ns['MinuteFlops'](t0=0, t0_UTC='fixture', geometries={}, active_gpus=[3])
    for ordinal, (start, end, work) in enumerate(((1, 2, value), (59, 61, value)), 1):
        reader.add_work(dict(gpu=3, record_id=f'3:fixture:{ordinal}', host_begin=start, host_completed=end,
                             time_bounds_verified=True, stream_join_verified=True), useful_flops=work)
    minute = reader.finish(observed_end=600, capture_complete=True)
    check('real_minute_leaf_straddle_no_uniform_interpolation', minute['windows'][0]['active_allocation']['useful_FLOPs_lower'] == value
          and minute['windows'][0]['active_allocation']['useful_FLOPs_upper'] == 2 * value
          and minute['windows'][1]['active_allocation']['useful_FLOPs_lower'] == 0)
    check('all10_windows_exact600_and_two_denominators', len(minute['windows']) == 10 and minute['complete600_capture']
          and minute['whole']['active_allocation']['MFU_lower_pct'] > minute['whole']['full_six_hardware']['MFU_lower_pct'])
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 * 2**30, 'CPU2GiB bound')
    result = dict(schema='baseline32k_unsloth_useful_matrix_attention_contract_CPUproof_v1',
                  created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
                  scope='Pure source/represented-metadata arithmetic proof, not a runtime observer or numerical/quality qualification.',
                  proof_source_sha256=digest(read(pathlib.Path(__file__))), source_pins=pins,
                  source_AST_sha256={**expected, 'MinuteFlops': node_hash(reader_node)}, checks=len(checks), checks_passed=checks,
                  elapsed_seconds=time.monotonic()-started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  text_geometry=dict(E2B=dict(projections=205, PLE_linears=71, local_layers=28, global_layers=7,
                      shared_tail_layers=20, r32_text_projection_elements=sum(32*(p['K']+p['N']) for p in small['projections']),
                      caveat='Whole multimodal adapter inventory is not inferred from active text projection count.'),
                      large=dict(projections=410, packed_header_shapes_checked=410, local_layers=50, global_layers=10,
                                 shared_KV_layers=0, PLE_linears=0, r32_text_projection_elements=large_lora,
                                 caveat='Full multimodal adapter element count is not the active text-only projection inventory.')),
                  retained_development_failure='First source proof rejected an assumed equality between active text-only LoRA elements and full multimodal adapter elements. Header-joined text shapes give244858880; no runtime payload changed or read. Successful proof uses the text-path scope.',
                  actual_runtime_query_pass_ledger_present=False, actual_useful_FLOPs=None, MFU=None,
                  sample_metadata_ledger_result=count_ledger([event]), runtime_contract=runtime_contract())
    output = pathlib.Path(__file__).with_suffix('.json')
    require(not output.exists(), 'Append-only proof output')
    encoded = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    require(len(encoded) <= 256 * 1024, 'Compact proof receipt')
    output.write_bytes(encoded)
    print(json.dumps(dict(passed=True, checks=len(checks), source_sha256=result['proof_source_sha256'],
                         output=str(output), output_sha256=digest(encoded), bytes=len(encoded),
                         elapsed_seconds=result['elapsed_seconds'], peak_RSS_bytes=result['peak_RSS_bytes'])))


def runtime_contract():
    return dict(
        numerator='Source-proven useful matrix+attention mathematics, multiply-add=2; dense-BF16-equivalent for nativeW4A16 as well. Actual instruction/tensorpipe utilization unknown.',
        excluded='Padding/ended queries, redundant cache recomputation, GC or offloaded-head replay, sampler expansion, copies, quant unpack/dequant, optimizer, lookup, normalization/RoPE/softmax/pointwise loss. Report excluded executed overhead separately; all-math total remains unknown.',
        head='Selected-logprob head FW2*M*H*V plus required frozen-head inputVJP2*M*H*V. Chunk row partitions sumM. EfficientGRPO.forward differentiates selectedlogps, not hidden states; custom backward returns saved logprobgradient with zero dense GEMMs. Optional upstream scale contributes at most M+1 scalar multiplies, not another head/body VJP.',
        decoder='Frozen base projection FW2*M*K*N and required inputVJP2*M*K*N only. LoRA FW2*M*r*(K+N); dB/dLow/dA/dX individually tagged. Embedding/PLE table lookup is not a vocabulary GEMM; E2B actual PLE projection rows counted separately.',
        attention='Actual mask-proven logical query/key positions after cache update/borrowedKV, per row/layer/pass. FW QK+PV4*Hq*D*pairs; VJP2*Hq*D*pairs*(dP+dQ+dK+dV). dP needed only for dQ or dK. Borrower has attention work but no producer K/V projections. GQA attention uses Hq; KV projections Hkv. Neither denseT^2 nor W*T inferred from cap alone.',
        head_route='Witness normal vs offloaded vs packed/raw-logit helper and actual returned-hidden width. Offloaded helper recomputes FW in backward (useful replay0); offloadFalse configuration alone does not prove this internal branch absent. Missing route/device/residency evidence stays unknown.',
        required_event_fields=['policy_epoch', 'sample/group/row', 'pass_tag', 'layer/operation/query_identity',
                               'actual_module_K/N/rank/trainability/adapter_mode', 'physical/useful_row_mapping',
                               'actual_cache_positions/key_lengths/mask_provenance', 'actual_compute_GPU/UUID',
                               'native_call_return/completion_bounds/common_monotonic_clock'],
        pass_tags=sorted(PASS_TAGS),
        hooks=[
          dict(source=str(TRAINER), line=4877, seam='_generate_single_turn and model.generate existing return wrapper',
               fields='Join existing returned CPU ID lists once per sequence, first effective STOP inclusive, prompt/tool/loss masks, parent generate/row identities. Last emitted token has no required next body/head pass. No per-token CPU transfer.'),
          dict(source=str(GEMMA), line=1230, seam='Gemma4TextAttention.forward after real cache update/sharedKV and before attention_interface',
               fields='Existing tensor shape/stride/device and source-verified mask/cache branch; query/key logical positions and actual producer identity. Unknown opaque mask must not become assumed causal/window. No dense-mask copy or compiler-body instrumentation.'),
          dict(source=str(TRAINER), line=2106, seam='grpo_accumulated_loss actual current model+compute_logprobs_chunk routes',
               fields='Current learner primal/head rows separate from reference/old scoring; frozen/input/LoRA VJP requirements. Checkpoint context distinguishes initial FW from recompute; grad_enabled alone insufficient. Query ledger below compiler or exact compiled-graph source witnesses required.'),
          dict(source=str(TRAINER), line=153, seam='chunked_hidden_states_selective_log_softmax outer frontend',
               fields='Actual hidden/index rows, head device/trainability, normal/offloaded branch and required target masks. Do not multiply by configured chunk count. Retain existing head specialization/functional hooks and original call objects; no hooks around torch.func.'),
          dict(source=str(TRAINER), line=1155, seam='UnslothEfficientGRPO.forward/backward existing boundary',
               fields='Selected-logprob functional VJP tag and saved-gradient return tag; no vocabulary/body credit at either boundary. Pointwise loss separate. Same ctx and tensor return objects.'),
          dict(source=str(TRAINER), line=5310, seam='_generate_and_score_completions conditional old/reference calls',
               fields='Actual old-scoring predicate GAS%generate_every!=0 or vLLM; beta reference branch and active/ref/disabled adapter mode. Detached/reused oldlogps is no model pass.'),
        ],
        minute_reader=dict(source=str(H/'baseline32k-inference600-observer-v1.py'), API='MinuteFlops.add_work',
            reuse='Scalar source-proven event amount only; fresh FIFO record IDs, query/work dedup before reader. Strong event/query all-stream completion evidence or unknown bounds, no extra fences. Conservative contained/intersecting bounds, no uniform split of straddles.',
            scopes='One fixed contiguous600 after declared warmup and every ten60s windows include generation/reward/reference/current/learner/checkpoint/waits. PerGPU and active nominal allocation AND fullsix1124.1TF/s; all6power/PM counters sameinterval. Reserved/placed cards do not acquire FLOPs.'),
        qualification='Only actual finite/nonzero GRPO advantages, finite gradients, positiveLR and parameterdelta prove genuine update. Zero variance/globalstep alone never qualifies; beta/reference-only signal separate. FLOPs need actual required-work ledger even with genuine updates. Current functional8/12 receipts lack that ledger; do not publish MFU from tokens/slots/config or placement.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prove', action='store_true')
    args = parser.parse_args()
    if args.prove:
        prove()
    else:
        print('DEFAULT_OFF: pure metadata/source proof only; use --prove')

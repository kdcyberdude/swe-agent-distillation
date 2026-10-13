#!/usr/bin/env python3
"""CPU-only capacity arithmetic; no model import, launch, lease or admission."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
from datetime import datetime, timezone

resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
assert os.sched_getaffinity(0) == {43}
R = Path('/home/kd/Desktop/proj/gemma_swe')
H = R / 'benchmarks/training_perf/research'
META = R / 'benchmarks/results/training_perf/unsloth-large-QAT-model-metadata-v2'
OLD = Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197/rl32k-longbench-large-pilot-calibration-group8-v3/reference.json')
SOURCES = [META/'config.json', META/'model.safetensors.header.json', OLD,
    H/'baseline32k-TP4-real-projection-operation-closed-readout-v2.json',
    H/'baseline32k-TP4-packed-LoRA-sharding-source-audit-v1.json',
    H/'baseline32k-large-INT4-dense-cache-learner-transition-audit-v1.json',
    H/'baseline32k-TP4-whole-MLP-operation-worker-PREP-v1.json',
    R/'benchmarks/training_perf/references.json', Path(__file__)]
pins = [dict(path=str(p), bytes=p.stat().st_size,
             sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in SOURCES]
config = json.loads(SOURCES[0].read_text())['text_config']
header = json.loads(SOURCES[1].read_text())
actual = json.loads(OLD.read_text())
audit = actual['placement_audits'][0]
ref = json.loads((R/'benchmarks/training_perf/references.json').read_text())
assert audit['tied_embedding_head'] and actual['closed']
assert actual['trainable_parameters'] == 266963456
assert config['hidden_size'] == 5376 and config['intermediate_size'] == 21504
assert config['num_hidden_layers'] == 60 and config['num_kv_shared_layers'] == 0
assert config['hidden_activation'] == 'gelu_pytorch_tanh'
assert actual['effective_GRPOConfig_after_trainer']['optim'] == 'adamw_8bit'
assert actual['effective_GRPOConfig_after_trainer']['gradient_accumulation_steps'] == 8
assert actual['effective_GRPOConfig_after_trainer']['per_device_train_batch_size'] == 1
GiB = 2**30
rank = 32
hidden = 5376
tokens = 32768
one_hidden = tokens * hidden * 2
projection = []
for name, item in header.items():
    if name.startswith('model.language_model.layers.') and name.endswith('.weight_packed'):
        layer = int(name.split('.')[3])
        output, packed_input = item['shape']
        inp = 8 * packed_input
        scales = header[name.removesuffix('weight_packed') + 'weight_scale']
        assert scales['shape'] == [output, inp // 32]
        role = name.split('.')[-2]
        style = 'row' if role in ('o_proj', 'down_proj') else 'column'
        projection.append(dict(layer=layer, role=role, output=output, input=inp, style=style))
assert len(projection) == 410
text_lora = sum(rank * (p['output'] + p['input']) for p in projection)
assert text_lora == 244858880
extra_lora = actual['trainable_parameters'] - text_lora
assert extra_lora == 22104576
frozen_packed = [0] * 60
frozen_other = [0] * 60
extras = 0
embedding = 0
for item in audit['parameters']:
    if item['trainable']:
        assert item['dtype'] == 'torch.float32'
        continue
    name = item['name']
    match = re.search(r'\.language_model\.layers\.(\d+)\.', name)
    if match:
        target = frozen_packed if name.endswith(('weight_packed', 'weight_scale')) else frozen_other
        target[int(match.group(1))] += item['bytes']
    elif '.embed_tokens.' in name:
        embedding += item['bytes']
    elif '.lm_head.' not in name:
        extras += item['bytes']
assert embedding == 2818572288
assert sum(frozen_packed) == sum(
    v['data_offsets'][1] - v['data_offsets'][0]
    for n, v in header.items() if n.startswith('model.language_model.layers.')
    and n.endswith(('weight_packed', 'weight_scale')))
peaks = [ref['gpus'][name]['dense_bf16_fp32_acc_tflops']
         for name in ref['installed']['training_gpu_models']]
peak_sum = sum(peaks)
assert math.isclose(peak_sum, 1124.1)
hardware = {x['logical']: x for x in actual['hardware']['devices']}


def lora_local(layers, tp):
    """Keep r32; retain replicas and only split projection feature axes."""
    values = []
    for p in projection:
        if p['layer'] not in layers:
            continue
        o, i = p['output'], p['input']
        if p['style'] == 'column':
            assert o % tp == 0 and (o // tp) * rank % 256 == 0
            values.extend([rank * i, (o // tp) * rank])
        else:
            assert i % tp == 0 and (i // tp) % 256 == 0
            values.extend([rank * (i // tp), o * rank])
    assert all(n >= 4096 and n % 256 == 0 for n in values)
    return sum(values), len(values)


def optimizer_bytes(n):
    # FP32 parameters + FP32 accumulated gradients + two uint8 states +
    # two FP32 absmax values per original 256-element block.
    assert n % 256 == 0
    return 10 * n + 8 * (n // 256)


def stage_rows(groups, layer_counts, tp, microbatches, saved_counts, sp, batch=1):
    rows = []
    start = 0
    for stage, (gpus, count, saved) in enumerate(zip(groups, layer_counts, saved_counts)):
        layers = list(range(start, start + count))
        n, tensors = lora_local(layers, tp)
        for gpu in gpus:
            packed = sum(frozen_packed[x] for x in layers) // tp
            replicated = sum(frozen_other[x] for x in layers)
            # A single TP group shares one tied vocab-sharded weight. PP keeps
            # read-only canonical copies at the first and last stages.
            vocab = embedding // tp if stage in (0, len(groups)-1) else 0
            sidecar = extras + optimizer_bytes(extra_lora) if gpu == groups[0][0] else 0
            states = optimizer_bytes(n)
            checkpoints = count * saved * one_hidden * batch // (tp if sp else 1)
            # Stage endpoints, current residual, forward send and backward recv.
            # Count four full hidden buffers, conservatively even with SP.
            boundary_reserve = 4 * one_hidden * batch
            persistent = packed + replicated + vocab + sidecar + states
            safety_reserve = 2 * GiB
            remaining = hardware[gpu]['total_bytes'] - persistent - checkpoints - boundary_reserve - safety_reserve
            rows.append(dict(physical_GPU=gpu, stage=stage, layers=[start, start+count-1],
                TP=tp, sequence_sharded_checkpoints=sp, batch_per_microbatch=batch,
                simultaneous_saved_microbatches=saved, decoder_packed_scale_bytes=packed,
                decoder_other_frozen_parameter_bytes=replicated, vocab_weight_bytes=vocab,
                vision_other_and_conservative_adapter_states_bytes=sidecar,
                local_text_adapter_parameters=n, local_text_adapter_tensors=tensors,
                local_text_adapter_parameter_gradient_8bit_state_bytes=states,
                persistent_named_bytes=persistent, checkpoint_hidden_bytes=checkpoints,
                four_full_hidden_boundary_reserve_bytes=boundary_reserve,
                driver_allocator_workspace_reserve_bytes=safety_reserve,
                historical_total_device_bytes=hardware[gpu]['total_bytes'],
                remainder_for_live_block_attention_head_and_unlisted_bytes=remaining,
                remainder_GiB=remaining/GiB, fit_qualified=False))
        start += count
    assert start == 60
    return rows


def pipeline_schedule(stages, batches):
    # Standard non-interleaved flush 1F1B local event ordering. This checks
    # saved-activation ownership, not clocks, deadlock freedom or speed.
    rows = []
    for stage in range(stages):
        warm = min(stages - stage - 1, batches)
        events = [('F', i) for i in range(warm)]
        for i in range(batches-warm):
            events.extend([('F', i+warm), ('B', i)])
        events.extend(('B', i) for i in range(batches-warm, batches))
        live = set()
        maximum = 0
        for kind, m in events:
            if kind == 'F':
                assert m not in live
                live.add(m)
            else:
                assert m in live
                live.remove(m)
            maximum = max(maximum, len(live))
        assert not live
        rows.append(dict(stage=stage, max_saved=maximum, events=events))
    return rows


schedule = pipeline_schedule(3, 8)
saved = [x['max_saved'] for x in schedule]
assert saved == [3, 2, 1]
tp2 = stage_rows([[0, 1], [2, 3], [4, 5]], [24, 18, 18], 2, 8, saved, True)
tp2_replicated = stage_rows([[0, 1], [2, 3], [4, 5]], [24, 18, 18], 2, 8, saved, False)
tp4b1 = stage_rows([[5, 2, 3, 4]], [60], 4, 8, [1], True)
tp4b2 = stage_rows([[5, 2, 3, 4]], [60], 4, 4, [1], True, batch=2)
assert all(x['remainder_GiB'] > 0 for x in tp2 + tp4b1 + tp4b2)
assert tp2_replicated[0]['remainder_GiB'] < 0
assert one_hidden * 2 * 60 / GiB == 39.375
assert (31488 * hidden * 2) * 2 * 60 / GiB == 37.8369140625
stage_effective = [2 * min(peaks[g] for g in pair) for pair in [[0, 1], [2, 3], [4, 5]]]
fixed_split_effective = 60 / max(n / f for n, f in zip([24, 18, 18], stage_effective))
checks = [
    '410 original packed text projections reconstructed from header metadata only',
    'Header packed/scale byte sum equals retained actual frozen-parameter inventory',
    'Actual FP32 LoRA census = 244858880 text + 22104576 vision = 266963456',
    'Retained tied embedding/head pointer gate passed; PP counts two endpoint copies',
    'TP2 and TP4 r32 feature partitions preserve original 256-element optimizer blocks',
    '1F1B eight-microbatch local ordering saves at most 3/2/1 microbatches',
    'Every candidate accounts for all 60 layers and every selected physical GPU',
    'Unsharded TP2 PP3 first-stage checkpoints alone violate full memory budget',
    'No GPU framework, model tensor payload, Docker, lease, queue or network calls',
]
result = dict(schema='baseline32k_large_TP_SP_PP_memory_plan_v1', created_UTC=datetime.now(timezone.utc).isoformat(),
    source_pins=pins, status='CPU_CAPACITY_PLAN_ONLY_NO_DISPATCH_OR_MODEL_QUALIFICATION',
    resources=dict(CPU_ids=[43], threads=1, address_space_bytes=2*GiB, GPU_calls=0),
    decision='Prefer TP2 x PP3 with sequence-sharded layer checkpoints and flush 1F1B over existing eight B1 learner microbatches. Keep TP4+SP B1 as a simpler four-GPU integration option. Await immutable whole-MLP result; do not dispatch a full-model candidate yet.',
    current_control='Root reports controlled all-six native large pilot v9 running; immutable whole-MLP v1 waits behind that owner and GPU4 gate. This CPU plan does not alter the queue.',
    comparable_contract=dict(context_cap=32768, planning_tokens_per_row=32768, actual_prompt_tokens=31488,
        planning_batch_per_microbatch=1, existing_group_size=8, existing_accumulation=8,
        r=32, alpha=64, optimizer='native adamw_8bit', LoRA_dtype='FP32', base='represented native QAT packed INT4/BF16',
        masks_and_objective='Keep all eight completions, original reward normalization, per-row masks/token normalization, genuine learner gradients and exactly one logical optimizer update after the same accumulation. Do not substitute a summed token-average loss if native loss averages rows.',
        sampling='Any concurrent generation is a separately qualified schedule: unchanged frozen adapter epoch, full-support native probabilities, actual behavior q, ordered eight-response regrouping, EOS and cap. Different RNG consumption must be disclosed.'),
    conditional_utilization_ceiling=dict(reference_dense_BF16_TFps=peak_sum, largest_single_GPU_TFps=max(peaks),
        serial_one_GPU_at_a_time_percent=100*max(peaks)/peak_sum,
        condition='Only if every useful critical-path operation is strictly serial across devices, with no overlapping useful work; nominal boost references and useful dense BF16 FLOP convention. Per-kernel overlap trace is needed to establish that condition. GPU residency/DataParallelGPUs=1 alone does not prove it.',
        implication='Under that condition, ideal local kernels cannot reach 25% of all-six nominal capacity. True tensor or pipeline concurrency is required; recomputation, waits, FP32 LoRA work and host overhead lower useful MFU further.',
        not_a_measured_MFU_or_hardware_limit=True),
    model=dict(hidden=hidden, intermediate=21504, layers=60, local_layers=50, global_layers=10,
        query_heads=32, local_KV_heads=16, global_KV_heads=4, local_D=256, global_D=512,
        activation='gelu_pytorch_tanh', global_K_equals_V_projection=True, global_KV_storage_separate=True,
        original_text_LoRA_parameters=text_lora, original_other_LoRA_parameters=extra_lora,
        decoder_packed_scale_bytes=sum(frozen_packed), decoder_other_frozen_parameter_bytes=sum(frozen_other),
        tied_vocab_weight_bytes=embedding, extra_vision_and_other_frozen_parameter_bytes=extras,
        census_scope='Retained closed native v3 actual named parameters plus original tensor header; not a live unique allocator census. Pointer-tied embedding/head counted once within TP group. Small duplicated norms/buffers are not individually deduplicated; missing buffers/pools must fit reserve. No 17.338 GiB planner forecast used as actual resident storage.'),
    checkpoint_arithmetic=dict(one_B1_32768_BF16_hidden_bytes=one_hidden,
        naive_B2_31488_all60_GiB=31488*hidden*2*2*60/GiB,
        naive_B2_32768_all60_GiB=2*one_hidden*60/GiB,
        TP4_SP_B1_32768_all60_GiB=one_hidden*60/4/GiB,
        TP4_SP_B2_32768_all60_GiB=2*one_hidden*60/4/GiB,
        formula='B*T*H*2*local_layer_count*simultaneously_saved_microbatches / TP when stored sequence-sharded; otherwise no /TP.',
        warning='Sharded MLP intermediates do not automatically shard residual layer checkpoint inputs. SP needs explicit gather/reduce-scatter autograd and checkpoint ownership.'),
    TP2_PP3=dict(groups=[[0,1],[2,3],[4,5]], layers_per_stage=[24,18,18],
        capacities=tp2, counterfactual_without_SP=tp2_replicated, local_1F1B_schedule=schedule,
        pipeline_fill_reference_fraction=8/10, effective_equal_shard_stage_TFps=stage_effective,
        uniform_layer_work_fixed_split_ceiling_TFps=fixed_split_effective,
        uniform_layer_work_fixed_split_with_fill_all6_percent=100*fixed_split_effective*(8/10)/peak_sum,
        ceiling_scope='Optimistic uniform decoder work and balanced schedules only; head/endpoints, long attention, stage communication, recompute, actual per-layer time and mixed-pair efficiency change this. No 25% promise or measured speedup.',
        requirements=['Two-rank head and packed-LoRA partitioning including native optimizer-state ownership.',
            'SP checkpoint gather and row reduce-scatter before block integration; no CPU saved tensors.',
            'Three-stage flush 1F1B: all eight responses/advantages ready before learner; weight update only after eight backward passes.',
            'Stage-local retained caches/checkpoints and matched P2P forward activation/backward adjoint transfers.',
            'Original chunked GRPO head at last stage with canonical read-only tied-weight copy; no full sequence by vocabulary logits.',
            'Fresh route measurement for proposed TP pairs and PP boundaries; prior 2->3->4->5 TP4 ring does not qualify them.',
            'Choose final stage split using actual timed complete decoder blocks including global/local attention and endpoint head, not nominal TFLOPs alone.']),
    TP4_SP_alternative=dict(GPUs=[5,2,3,4], B1=tp4b1, B2=tp4b2,
        equal_shard_compute_reference_TFps=4*min(peaks[g] for g in [5,2,3,4]),
        equal_shard_all6_ceiling_percent=100*4*min(peaks[g] for g in [5,2,3,4])/peak_sum,
        limitation='Whole-model TP4 B1 + SP remains unimplemented. B2 has substantially less live-block allowance; isolated projection success is not proof a complete block or model fits. Four reserved-GPU and all-six MFU denominators must be reported separately.'),
    TP3_PP2=dict(groups=[[0,1,5],[2,3,4]], standard_equal_head_partition_valid=False,
        indivisible_dimensions={'query_heads':32,'local_KV_heads':16,'global_KV_heads':4},
        MLP_intermediate_per_rank=21504//3,
        potential_uneven_GQA=dict(local_Q=[12,10,10], local_KV=[6,5,5], global_Q=[16,8,8], global_KV=[2,1,1]),
        blockers='Keep whole GQA groups; unequal projection and attention widths, variable-size collectives/head assembly, global-attention 2:1:1 imbalance, KV cache metadata, replicated LoRA gradients and original 8bit block mapping require new semantics/cost proof. MLP divisibility and homogeneous SMs alone do not qualify TP3. Do not pass world_size=3 to equal-head TP code.'),
    communication=dict(hidden_payload_B1_32768_bytes=one_hidden,
        TP2_decoder_24layer_per_rank_sent_bytes_no_recompute=24*4*2*(2-1)/2*one_hidden,
        TP2_decoder_24layer_per_rank_sent_bytes_with_one_forward_recompute=24*6*2*(2-1)/2*one_hidden,
        volume_scope='Ideal ring send bytes for two attention/MLP row-output and two input-adjoint all-reduces per layer. SP replaces them with gather/reduce-scatter pairs of the same ideal aggregate volume. Extra forward recompute adds two equivalent all-reduces. Excludes receive bytes, headers, replicated adapter-gradient buckets, pipeline boundaries, head, padding and topology contention. Eight microbatches multiply these bytes by eight.',
        PP_boundary_per_rank_each_direction_bytes=one_hidden//2,
        boundary_condition='Preserve matching sequence shards between TP2 stages; this assumes rank-to-rank P2P send of a shard and symmetric backward receive. Full-hidden pipeline transfer costs twice this.',
        replicated_adapter_gradient_reduction='Accumulate local A/B partials over all eight microbatches then SUM the correctly owned replicated gradient bucket before native norm/optimizer. Input adjoints cannot be deferred this way. Verify logical parameter counted once and native accumulation roundoff.',
        direct_transport='No host payload staging. Historical capability and TP4 CUMEM ring are evidence only for those operations/routes; fresh proposed pair/PP route witness is required.',
        optimization_order='Prove complete block and SP semantics, then profile critical-path communication/compute overlap and batch collectives. A monolithic kernel cannot erase required bytes or fix sequential placement.'),
    live_peak_contract=dict(fit=False, remainder_means='Historical board total minus named persistent storage, checkpoint residency, four full hidden boundary buffers and 2 GiB unclassified reserve. Remaining bytes must hold actual live block, attention and chunked head. Positive remainder is a necessary capacity screen, not a fit proof or a guaranteed upper bound.',
        optimizer_state_formula='10*n + 8*ceil(n/256) bytes for FP32 parameters/gradients plus two uint8 moments and FP32 block absmax; all proposed shards align original 256-value blocks. Native qmaps/step and allocator overhead go in reserve. Other adapters are conservatively charged gradients/moments even if inactive text-only vision modules never create them.',
        unresolved=['Complete MLP peak and common-start timings pending queued experiment.',
            'D512/local attention forward/backward live workspace, kernel eligibility and overlap; no dense T squared score or mask allocation.',
            'SP gather/reduce-scatter staging lifetimes and checkpoint recomputation peak.',
            'Original GRPO chunked head and gradient bridge live peak; full logits at B1/T32768 are 16 GiB BF16 before softmax.',
            'CUDA contexts, NCCL buffers, compilation caches, asynchronous lifetimes, actual free budget and other owned work.'],
        inference_cache='Separate phase: source formula at B1/T32768 is 3.28125 GiB full-model rolling BF16 KV before TP/PP; global K/V are distinct after normalization/RoPE. Per-microbatch caches persist across decode. Release/retain actual cache owners according to native contract before learner; no assumed free from NVML alone.'),
    exact_next_gates=[
        'Close and independently read the already queued whole-MLP v1. Numeric or full-M fit failure stops architectural promotion; do not mutate its sources.',
        'Use cheap CPU shape/ownership checks to prepare one local+global complete decoder block with actual r32 parameters and an SP checkpoint round trip. Higher-precision retained-input reference for forward and all VJPs; native AdamW8bit update mapping checked separately.',
        'Root admits a bounded complete-block allocation only after existing all-six owner closes and fresh owner/lease checks. Obtain live peak and timed range before full model allocation.',
        'Select TP2 x PP3 versus TP4+SP using block peak and communication/cost evidence. Add a CPU pipeline dependency/normalization schedule test before GPU PP integration.',
        'Short genuine matched learner update and retained-input numerical gate, then full GRPO cycle with all eight completions, unchanged objective and comparable quality checks.',
        'Only a promising qualified candidate proceeds to the continuous 600-second post-warm-up useful MFU/DRAM/PCIe/energy interval with all ten minute windows. No dashboard-only reruns.'],
    CPU_verification=dict(passed=True, checks=checks),
    qualification=dict(capacity_arithmetic=True, current_model_concurrency_trace=False,
        full_model_fit=False, distributed_optimizer=False, genuine_GRPO_updates=False,
        sustained_MFU=False, speedup=False, training_quality=False))
out = Path(__file__).with_suffix('.json')
assert not out.exists()
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    conditional_serial_all6_percent=result['conditional_utilization_ceiling']['serial_one_GPU_at_a_time_percent'],
    TP2_PP3_remaining_GiB={x['physical_GPU']:x['remainder_GiB'] for x in tp2},
    TP4_B1_remaining_GiB={x['physical_GPU']:x['remainder_GiB'] for x in tp4b1},
    TP4_B2_remaining_GiB={x['physical_GPU']:x['remainder_GiB'] for x in tp4b2},
    CPU_checks=len(checks)), indent=2))

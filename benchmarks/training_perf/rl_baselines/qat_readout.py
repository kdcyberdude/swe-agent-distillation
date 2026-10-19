"""Save the qualified31B curve and complete the original five-entry baseline."""
import argparse
import csv
import datetime
import json
from pathlib import Path

from common import sha, write
from prepare import ARTIFACTS, ROOT
from readout import analyze, plot, plot_devices


def averages(report):
    return dict(model=report['model'], job=report['job'], status=report.get('status','closed_900_seconds'),
        seconds=report['window_seconds'], mfu_estimate_percent=report['approximate_mfu_percent'],
        power_method=report.get('power_method','Sampled NVML board power trapezoids'),
        mean_dram_gb_s=sum(w['dram_gb_s'] for w in report['windows'])/15,
        mean_board_watts=report['board_energy_joules']/900,
        board_energy_joules=report['board_energy_joules'],
        completed_optimizer_updates=report['completed_global_optimizer_updates'],
        nonzero_new_gradient_updates=report['useful_global_updates'],
        rollout_tokens_per_second_estimate=sum(w['generated_tokens_per_second_estimate']
            for w in report['windows'])/15,
        mean_pcie_read_write_gb_s=sum(g['pcie_read_gb_s']+g['pcie_write_gb_s']
            for w in report['windows'] for g in w['per_gpu'])/15,
        zero_advantage_learner_parts=report['zero_advantage_learner_parts'])


def run(label,hardware_window_only=False,energy_counter=False):
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    report = analyze(job,require_complete_cycle=not hardware_window_only,energy_counter=energy_counter)
    if report['model'] != 'our-31b-qat':
        raise ValueError('Existing local31B QAT entry required')
    ranks = [json.loads((job/f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
    for rank in ranks:
        if (rank['context'], rank['lora_rank'], rank['group_size']) != (32768, 32, 2):
            raise ValueError('31B context/rank/GRPO group changed')
        if 'qat_actor_state' in rank and not rank['qat_actor_representation_gate']['passed']:
            raise ValueError('Native packed inference replica gate failed')
        if 'qat_learner_head_group_gate' in rank and not all(g['passed'] for g in rank['qat_learner_head_group_gate']):
            raise ValueError('Learner grouped-head attention FP64 gates failed')
        if 'qat_learner_aligned_mask_gate' in rank and not all(g['passed'] for g in rank['qat_learner_aligned_mask_gate']):
            raise ValueError('Learner aligned-mask attention FP64 gates failed')
        if 'qat_learner_backward_head_gate' in rank and not all(g['passed'] for g in rank['qat_learner_backward_head_gate']):
            raise ValueError('Learner backward head-chunk FP64 gates failed')
        if 'qat_fused_decode_gate' in rank and not rank['qat_fused_decode_gate']['passed']:
            raise ValueError('Fused decode represented-value gate failed')
        if 'qat_FSDP_shard_placement' in rank and not all(g['passed'] and
                g['native_CUDA_parameter_bytes_exact'] for g in rank['qat_GPU_AdamW_gate']):
            raise ValueError('CPU-shard CUDA AdamW gates failed')
        if not all(g['passed'] for g in rank['qat_generation_attention_gate']):
            raise ValueError('31B represented attention gates failed')
        for name in ('qat_concat_placement_gates', 'qat_rotary_buffer_gates'):
            if not rank[name] or not all(g['represented_output_exact'] for g in rank[name].values()):
                raise ValueError('31B native output placement gates failed')
        gates = rank['qat_frozen_k_projection_gates']
        if len(gates) != 2 or not all(g['passed'] and g['finite'] for g in gates.values()):
            raise ValueError('31B native projection gates failed')
    report.update(rank_results_sha256=[sha(job/f'worker/consumer/run/rank{i}/result.json') for i in range(6)],
        readout_source_sha256=sha(Path(__file__)),
        core_readout_source_sha256=sha(Path(__file__).with_name('readout.py')),
        receipt_sha256=sha(job/'receipt.json'),
        recipe=dict(checkpoint=ranks[0]['quantization'], parallelism='six-rank FSDP',
            adapter_targets=['q_proj', 'v_proj'], optimizer='AdamW', learning_rate=1e-5,
            shard_placement=ranks[0].get('qat_FSDP_shard_placement','CUDA shards'),
            learner_SDPA_precision=ranks[0].get('qat_learner_SDPA_precision','native FP32'),
            KV_gradient_accumulation=ranks[0].get('qat_learner_KV_accumulation_device','native CPU'),
            allocation_phases=ranks[0].get('qat_allocator_phases','original allocator'),
            decode_fused_projection_reuse='qat_fused_decode_gate' in ranks[0],
            decode_weight_cache_headroom_bytes=ranks[0].get('qat_decode_weight_cache_headroom_bytes'),
            prepared_weight_transfer=('bounded pinned asynchronous CUDA copies' if
                'qat_pinned_staging_layers_limit' in ranks[0] else 'original blocking CUDA copies'),
            generation=('native packed inference replica, represented state from FSDP; ' if 'qat_actor_state' in ranks[0] else '')
                +'native KV-cached sampling, temperature1, top_p1, no top_k, max1024',
            objective='GRPO, G2, beta0, clip0.2; native policy factory25 learner'))
    prefix='our-31b-qat-partial-cycle' if not report['complete_cycle_900_qualified'] else 'our-31b-qat'
    write(ARTIFACTS/(prefix+'-curve.json'), report)
    write(ARTIFACTS/(label+'-curve.json'), report)
    plot_devices(report, ARTIFACTS/(prefix+'-per-gpu.png'))
    plot([report], ARTIFACTS/(prefix+'-curve.png'))
    summary = averages(report)
    write(ARTIFACTS/(prefix+'-averages.json'), dict(**summary, recipe=report['recipe'],
        complete_cycle_900_qualified=report['complete_cycle_900_qualified'],
        phase_seconds_per_rank=report['phase_seconds_per_rank'],
        sampled_power_gaps_per_gpu=report['sampled_power_gaps_per_gpu'],
        per_gpu=[dict(gpu=i, gpu_model=report['windows'][0]['per_gpu'][i]['model'],
            mfu_estimate_percent=sum(w['per_gpu'][i]['approximate_mfu_percent'] for w in report['windows'])/15,
            mean_dram_gb_s=sum(w['per_gpu'][i]['dram_gb_s'] for w in report['windows'])/15,
            mean_board_watts=sum(w['per_gpu'][i]['board_watts'] for w in report['windows'])/15)
            for i in range(6)]))
    rows = [dict(minute=w['minute'], **g) for w in report['windows'] for g in w['per_gpu']]
    with (ARTIFACTS/(prefix+'-per-minute-per-gpu.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    if not report['complete_cycle_900_qualified']:
        print(json.dumps(summary,indent=2))
        return
    previous = json.loads((ARTIFACTS/'accepted-baselines-summary-v2.json').read_text())
    if len(previous['accepted_models']) != 4 or previous['pending_models'] != ['our-31b-qat']:
        raise ValueError('Expected four retained controls and pending31B baseline')
    controls = [json.loads((ARTIFACTS/f'{name}-curve.json').read_text())
        for name in ('llama3-2-3b', 'unsloth-e2b', 'our-e2b')]
    gpt = json.loads((ARTIFACTS/'rl-baseline-gpt-oss-20b-32k-r32-900s-v24-curve.json').read_text())
    previous['accepted_models'] = [averages(r) for r in [*controls, gpt, report]]
    previous.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), complete=True,
        pending_models=[], latest_31B_job=str(job), latest_31B_curve_sha256=sha(ARTIFACTS/'our-31b-qat-curve.json'))
    write(ARTIFACTS/'accepted-baselines-summary-v3.json', previous)
    with (ARTIFACTS/'accepted-baselines-summary-v3.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary)); writer.writeheader(); writer.writerows(previous['accepted_models'])
    plot([*controls, gpt, report], ARTIFACTS/'baseline-curves-complete-v1.png')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job_label')
    parser.add_argument('--hardware-window-only',action='store_true')
    parser.add_argument('--energy-counter',action='store_true')
    args=parser.parse_args()
    run(args.job_label,args.hardware_window_only,args.energy_counter)

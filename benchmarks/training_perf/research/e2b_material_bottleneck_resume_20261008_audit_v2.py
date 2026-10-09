"""Small metadata/source audit of selected AV48; never reads a tensor or raw trace."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'e2b-material-bottleneck-resume-20261008-audit-v2.json'


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 8 * 2**20
    return json.loads(path.read_text())


def pin(path):
    path = Path(path)
    assert path.stat().st_size <= 8 * 2**20
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [46] and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    selected_path = HERE / 'e2b-sft-av-cache48-readout-resume-20261008-result-v2.json'
    selected = read(selected_path)
    assert selected['all294_loss_full100_gradient_hash_rows_exact'] is True
    assert selected['all100_adapters_allrank400Adam48_update1_arrays_exact'] is True
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48'
    result_path = job / 'worker/result.json'
    result = read(result_path)
    assert read(job / 'receipt.json')['exit_code'] == 0
    profiles = {}
    references = [pin(selected_path), pin(result_path), pin(job / 'receipt.json'), pin(__file__)]
    for rank in (1, 4):
        path = HERE / f'e2b-sft-av-cache-profile-readout-resume-20261008-rank{rank}-result-v1.json'
        row = read(path)
        assert len(row['all12_loss_full_gradient_rows_exact']) == 12 and row['all6_runtime_source_and_closed_guards_pass'] is True
        assert row['controlled_training_throughput'] is False
        p = row['profile']; total = p['GPU']['kernel_duration_sum_us']
        assigned_nccl = sum(g['CUDA_duration_us'] for g in p['groups'] if 'nccl' in g['kernel_name'].lower())
        assert assigned_nccl == 0
        unknown = sum(p['unknown_kernel_duration_us'].values())
        nccl = p['GPU']['NCCL_name_diagnostic_duration_us']
        assert unknown >= nccl
        class_sums = {}
        operator_sums = {}
        for g in p['groups']:
            cls = g['module_class']; phase = g['phase']; op = g['host_operator']
            class_sums[cls] = class_sums.get(cls, 0.) + g['CUDA_duration_us']
            key = phase + ' / ' + op
            item = operator_sums.setdefault(key, dict(kernel_count=0, CUDA_duration_us=0.))
            item['kernel_count'] += g['count']; item['CUDA_duration_us'] += g['CUDA_duration_us']
        profiles[str(rank)] = dict(coverage=p['coverage'], kernel_count=p['GPU']['kernel_count'],
            kernel_sum_us=total, kernel_union_us=p['GPU']['kernel_union_us'],
            class_summed_duration_fraction={k: v/total for k, v in class_sums.items()},
            largest_operators=sorted([dict(operator=k, **v) for k,v in operator_sums.items()], key=lambda x:-x['CUDA_duration_us'])[:12],
            unknown_us=unknown, all_NCCL_name_kernels_unassigned=True,
            NCCL_name_us=nccl, unknown_other_us=unknown-nccl,
            NCCL_evidence='The unchanged reader partitions every raw kernel into an assigned group or unknown. No assigned group contains an NCCL-name kernel; therefore its retained total is entirely unknown. No phase/wait/wire association is inferred.',
            CPU_launch_wait=p['CPU_launch_and_wait_diagnostics'], raw_trace_reparsed=False,
            source_coverage_gate_unchanged=True, original_limits=p['limits'])
        references.append(pin(path))
    phase_stats = {}
    phases = ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds', 'optimizer_seconds', 'final_sync_wait_seconds')
    for report in result['per_rank']:
        rows = report['rows'][1:]
        assert len(rows) == 48 and [r['repetition'] for r in rows] == list(range(1,49))
        phase_stats[str(report['rank'])] = {k:dict(mean_seconds=sum(r[k] for r in rows)/48, maximum_seconds=max(r[k] for r in rows)) for k in phases}
    sources = [ROOT/'benchmarks/training_perf/sft.py', ROOT/'benchmarks/gpu_setup/flops.py',
        ROOT/'benchmarks/training_perf/varying_input.py', ROOT/'benchmarks/training_perf/fused_softmax.py',
        ROOT/'benchmarks/training_perf/window_attention.py', ROOT/'benchmarks/training_perf/selective_checkpointing.py',
        HERE/'e2b_sft_critical_path_profile_v2_resume_20261008.py',
        HERE/'e2b_sft_critical_path_profile_readout_v3_resume_20261008.py']
    sft = sources[0].read_text(); parser = sources[-1].read_text()
    assert sft.index('        with profile as prof,') < sft.index('        gradient_start = time.perf_counter()')
    assert 'All raw CUDA kernel duration, including unknown/ambiguous and NCCL' in parser
    assert 'record_shapes=args.profile_shapes' in sft
    assert '    if varying:\n        report[\"arithmetic\"] = ' in sft and '"executed_covered_matrix_flops": None' in sft
    references += [pin(p) for p in sources]
    out = dict(schema='e2b_selected_AV48_material_bottleneck_source_audit_v1',
        status='MATERIAL_CANDIDATES_IDENTIFIED_EXPOSED_GAIN_UNRESOLVED', references=references,
        selected_performance=selected['performance']['AV_cache'], nominal_dense_BF16_TFLOPS=3*209.5+3*165.2,
        MFU_interpretation='25.1314% is useful modeled arithmetic / measured48-update wall / nominal dense BF16 peak. Causal/window useful work excludes checkpoint replay, dense masked/padded products and softmax/norm/activation/reduction/optimizer work. It is neither measured tensor instruction utilization nor an idle-time fraction.',
        executed_shape_rate='Unavailable for this current varying48 run: the original SFT deliberately publishes executed_covered_matrix_flops=None for varying inputs. Warmup dispatch observation does not establish the executed48-work numerator. No fabricated HFU rate.',
        architecture_routes='Source selector uses full dense recompute attention on SM120 ranks0,1,5, including local-window layers. SM89 ranks2,3,4 use packed pointer local attention and dense global fallback. Architecture differences are a work/precision/cache route, not independently measured hardware causality.',
        profile_scope='One warmup+update1, observed ranks1 and4 only. Context ends after forward/backward and before gradient validation, optimizer and final barrier. Export delays alter profile-worker end-of-update waits. No current full-update or48-update critical-path timeline.',
        profiles=profiles, actual_unprofiled_AV48_phase_statistics=phase_stats,
        warmup_only_shape_observation={str(r['rank']):r['arithmetic']['warmup_first_batch']['arithmetic'] for r in result['per_rank']},
        preserved_development_failure=pin(HERE/'e2b-material-bottleneck-resume-20261008-actual-CPU-receipt-v1.json'),
        next_decision=dict(priority='Expose whole-update launch gaps and collective waits before selecting a material integration.',
            CPU_first='Reuse retained raw traces with a bounded streaming CPU augmentation to retain unique host/runtime correlation, kernel start/end intervals and unassigned NCCL host identities. Associate collective source separately from original module95 gate; keep strict and verified-flow95 results unchanged. Report GPU interval complement within measured SFT scopes, runtime launch gap adjacency and overlapping communication; never sum host duration as savings.',
            material_arithmetic_candidates=['SM120 dense masked local attention and recomputed softmax: rank1 attention dominates assigned duration; a packed/fused route requires actual represented forward/backward numerical checks before integration.',
                'SM89 MLP forward/backward/replay matrix path: investigate exact geometries and original cache capacity, without changing frozen arithmetic or claiming allocation bottleneck.',
                'Host dispatch fusion only if exposed dependency-linked gaps remain after CPU timeline closure. Thousands of launches alone do not establish an achievable gain.'],
            GPU_followup='If the two retained rank traces cannot close whole-update exposure, prepare a selectedAV48 one-warmup/one-changing-update all6 bounded complete CPU/CUDA profile spanning forward, backward, gradient validation/clip, Adam and final synchronization, with original source/lease/state/caps. Parent must review cost and reserve all0–5 exclusively after GRPO leases close.',
            CPU_budget_proposal=dict(cores=1, math_threads=1, AS_RSS_GiB=2, inner_seconds=110, outer_seconds=120, raw_trace_write_GiB=0, output_MiB=32),
            no_new_GPU_cost_admitted=True, assignment_model_not_repeated=True,
            grouped_AV_fixed_fixture_trial='Rejected earlier: at most0.0371% optimistic48-loop saving under zero-overhead/all-exposed assumptions; no repeated integration.'),
        no_hardware_limit_or_occupancy_or_DRAM_or_PCIe_saturation_claim=True,
        CPU_resources=dict(affinity=[46], math_threads=1, AS_RSS_cap_bytes=128*2**20,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, seconds=time.monotonic()-began),
        new_framework_GPU_Docker_network_calls=0, raw_trace_or_tensor_payload_reads=0)
    assert not any(k in sys.modules for k in ('torch','numpy','triton','safetensors'))
    assert out['CPU_resources']['peak_RSS_bytes'] <= 128*2**20
    with OUT.open('x') as f: json.dump(out,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(dict(output=pin(OUT), resources=out['CPU_resources'])))


if __name__ == '__main__':
    main()

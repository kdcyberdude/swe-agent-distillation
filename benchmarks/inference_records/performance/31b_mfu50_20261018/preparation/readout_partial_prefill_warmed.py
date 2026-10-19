"""Compact the independently closed600s native run without changing work credit."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean,median

HERE=Path(__file__).resolve().parent
PEAK=1124100000000000


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,text):
    if path.exists():assert path.read_text()==text,'Preserve different prior readout'
    else:path.write_text(text)


def hardware(power,counters):
    boards=power['per_gpu'];devices=counters['per_gpu']
    return dict(sum_mean_board_watts=sum(row['board_power_watts']['mean'] for row in boards.values()),
        integrated_board_energy_J=sum(row['board_power_watts']['integral'] for row in boards.values()),
        minimum_power_coverage=min(row['board_power_watts']['coverage_fraction'] for row in boards.values()),
        aggregate_DRAM_read_GB_s=sum(row['metrics']['DRAM Read Bandwidth [Throughput %]']['mean_GB_s'] for row in devices.values()),
        aggregate_DRAM_write_GB_s=sum(row['metrics']['DRAM Write Bandwidth [Throughput %]']['mean_GB_s'] for row in devices.values()),
        aggregate_PCIe_RX_reported_NVML_kB_s=sum(row['pcie']['pcie_rx_nvml_kb_s']['mean'] for row in boards.values()),
        aggregate_PCIe_TX_reported_NVML_kB_s=sum(row['pcie']['pcie_tx_nvml_kb_s']['mean'] for row in boards.values()),
        all_DRAM_PCIe_coverage_passed=counters['all_six_DRAM_PCIe_coverage_passed'])


def readout():
    source=HERE/'partial_prefill_warmed_closed_audit_v1.json';closed=json.loads(source.read_text())
    assert 'native_diagnostic' in closed,closed.get('audit_failure','Native run not closed')
    native=closed['native_diagnostic'];work=native['useful_work'];seconds=native['seconds'];assert seconds==600
    rows=[]
    for minute in native['minute_windows']:
        w=minute['work']
        rows.append(dict(minute=minute['minute'],MFU_lower_pct=minute['MFU_lower_pct'],MFU_upper_pct=minute['MFU_upper_pct'],
            strict_lower_above_50=2*w['useful_FLOPs_lower']>60*PEAK,
            completed_calls=w['completed_calls'],prefill_tokens_per_full_wall_second=w['completed_uncached_prompt_tokens']/60,
            output_tokens_per_full_wall_second=w['completed_generated_tokens']/60,
            decode_excluding_first_per_full_wall_second=(w['completed_generated_tokens']-w['completed_calls'])/60,
            **hardware(minute['power_energy'],minute['hardware'])))
    assert [row['minute'] for row in rows]==list(range(1,11))
    elapsed=[row['stop']-row['start'] for row in work['completed_work']]
    replies=work['completed_generated_lengths'];contexts=native['completed_combined_context_lengths']
    result=dict(valid600_native_diagnostic=closed['warmed_partial_prefill_native_qualified'],
        native_MFU50_performance_window_qualified=native['native_MFU50_performance_window_qualified'],
        seconds=seconds,MFU_lower_pct=native['useful_BF16_reference_MFU_pct_lower'],
        MFU_upper_pct=native['useful_BF16_reference_MFU_pct_upper'],
        all_ten_lower_bounds_above_50=all(row['strict_lower_above_50'] for row in rows),
        prefill_tokens_per_full_wall_second=work['completed_uncached_prompt_tokens']/seconds,
        output_tokens_per_full_wall_second=work['completed_generated_tokens']/seconds,
        decode_excluding_first_per_full_wall_second=(work['completed_generated_tokens']-work['completed_calls'])/seconds,
        accepted_proposal_fraction=native['accepted_proposal_fraction'],completed_calls=work['completed_calls'],
        **hardware(native['power_energy'],native['hardware']),
        longest_completed_reply_tokens=max(replies),maximum_completed_combined_context_tokens=max(contexts),
        maximum_completed_context_fraction_of_32768=max(contexts)/32768,
        completed_replies_at_least2048_tokens=sum(value>=2048 for value in replies),
        completed_provider_latency_seconds=dict(mean=mean(elapsed),median=median(elapsed),maximum=max(elapsed)),
        latency_scope='Wholly-contained complete native nonstreaming provider calls; includes queue/prefill/decode. No per-request TTFT or phase latency inferred.',
        task_outcomes={key:native['summary'][key] for key in ('attempted','completed','resolved','interrupted','errors')},
        omitted_draft_work=closed['discarded_draft_work'],
        whole_cold_model_seconds=native['whole_cold_model_seconds'],
        whole_cold_integrated_board_energy_J=sum(row['board_power_watts']['integral'] for row in native['whole_cold_model_power_energy']['per_gpu'].values()),
        minute_windows=rows,full_quality_qualified=False,native_task_quality_qualified=False,
        final_goal_complete=False,source=str(source),source_sha256=sha(source),readout_source_sha256=sha(Path(__file__).resolve()),
        scope='Independent closure retains original client accepted-work lower/upper bounds and all ten exact minute windows. Crossing/unfinished/speculative/padding work gains no lower credit. GPU board power excludes host and PSU losses. Sustained performance, useful near32K, full1501/no-loss and native task-quality are separate obligations; this receipt does not promote a service or mark the goal complete.')
    save(HERE/'partial_prefill_warmed_compact_readout_v1.json',json.dumps(result,indent=2)+'\n')
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    save(HERE.parent/'partial_prefill_warmed600_v1_minutes.csv',stream.getvalue())
    print(json.dumps({key:result[key] for key in ('valid600_native_diagnostic','native_MFU50_performance_window_qualified','MFU_lower_pct','MFU_upper_pct','all_ten_lower_bounds_above_50','prefill_tokens_per_full_wall_second','decode_excluding_first_per_full_wall_second','sum_mean_board_watts','aggregate_DRAM_read_GB_s','aggregate_DRAM_write_GB_s','longest_completed_reply_tokens','maximum_completed_combined_context_tokens','task_outcomes')}))


if __name__=='__main__':readout()

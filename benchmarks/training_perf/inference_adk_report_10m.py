"""Export audited ADK measurements with explicit missing cases and GPU units."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def export(campaign,output):
    plan=json.loads(campaign.read_text());summary=[];devices=[];missing=[];sources={}
    for case in plan['rows']:
        for phase in ('baseline','mirage'):
            evidence=case.get(phase,{})
            path=Path(evidence['readout']) if evidence.get('readout') else None
            identity=dict(model=case['model'],context_tokens=case['context_tokens'],phase=phase)
            if path is None or not path.is_file():
                missing.append(identity|dict(status=evidence.get('status','unmeasured')));continue
            r=json.loads(path.read_text());sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            if (not r['valid_10minute_workload'] or r['seconds']!=600 or
                r['context']['configured']!=case['context_tokens'] or r['model']!=case['model']):
                raise ValueError('Only audited full10minute context-matched readouts belong in the table')
            m=r['request_metrics'];p=r['power_energy'];q=r['measurement_summary']
            precision=r['precision_normalized_reference'] if case['model']=='Qwen3.8-27B-FP8' else None
            row=identity|dict(image_id=r['image_id'],seconds=r['seconds'],compaction_tokens=r['context']['compaction_threshold'],
                prompt_min=r['context']['minimum'],prompt_median=r['context']['median'],prompt_max=r['context']['maximum'],
                completed_tasks=q['completed'],resolved_tasks=q['resolved'],interrupted_tasks=q['interrupted'],runtime_errors=q['errors'],
                completed_calls=m['completed_provider_calls'],computed_prefill_tokens_per_second=m['computed_prefill_tokens_per_prefill_second'],
                decode_tokens_excluding_first_per_second=m['generation_tokens_excluding_first_per_decode_second'],
                completed_output_tokens_per_wall_second=m['completed_output_tokens_per_full_wall_second'],mean_TTFT_seconds=m['mean_TTFT_seconds'],
                useful_arithmetic_reference_pct_lower=precision['pct_lower'] if precision else r['useful_matrix_MFU']['BF16_reference_pct_lower'],
                useful_arithmetic_reference_pct_upper=precision['pct_upper'] if precision else r['useful_matrix_MFU']['BF16_reference_pct_upper'],
                arithmetic_reference='original precision with GDN mapping bracket' if precision else 'dense BF16/FP32 accumulate peak',
                six_board_mean_watts=p['sum_mean_board_watts'],observed_power_integral_joules=p['observed_power_integral_joules'],
                min_power_coverage_fraction=p['min_power_coverage'],all_six_DRAM_PCIe_coverage=r['hardware']['all_six_DRAM_PCIe_coverage_passed'],
                six_GPU_sum_mean_DRAM_read_GB_s=0.,six_GPU_sum_mean_DRAM_write_GB_s=0.,readout=str(path))
            for gpu in range(6):
                h=r['hardware']['per_gpu'][str(gpu)];b=p['per_gpu'][str(gpu)];metrics=h['metrics']
                read=metrics['DRAM Read Bandwidth [Throughput %]']['mean_GB_s'];write=metrics['DRAM Write Bandwidth [Throughput %]']['mean_GB_s']
                devices.append(identity|dict(gpu=gpu,uuid=h['uuid'],mean_board_watts=b['board_power_watts']['mean'],
                    mean_DRAM_read_GB_s=read,mean_DRAM_write_GB_s=write,
                    mean_PCIe_RX_hardware_percent=metrics['PCIe RX Throughput [Throughput %]']['mean'],
                    mean_PCIe_TX_hardware_percent=metrics['PCIe TX Throughput [Throughput %]']['mean'],
                    mean_PCIe_RX_NVML_KB_s=b['pcie']['pcie_rx_nvml_kb_s']['mean'],
                    mean_PCIe_TX_NVML_KB_s=b['pcie']['pcie_tx_nvml_kb_s']['mean'],readout=str(path)))
                row['six_GPU_sum_mean_DRAM_read_GB_s']+=read;row['six_GPU_sum_mean_DRAM_write_GB_s']+=write
            summary.append(row)
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in (('measurements.csv',summary),('per_gpu_bandwidth_power.csv',devices)):
        if rows:
            with (output/name).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'coverage.json').write_text(json.dumps(dict(measured_cases=len(summary),requested_cases=len(plan['rows'])*2,
        missing=missing,readouts_sha256=sources,report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Observed600second means and actual trajectories; different generated work is not an equal-work causal speedup. Matrix arithmetic references are not physical utilization; GDN mapping/in-flight work are bounded in source readouts. Power integral covers observed samples, excludes host. DRAM GB/s is hardware-counter-derived; PCIe hardware percentages and NVML KB/s retain original units. Task counts do not establish a paired functional-quality gate. Missing cases remain incomplete; no promotion.'),indent=2)+'\n')
    return dict(measured=len(summary),requested=len(plan['rows'])*2,output=str(output))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();print(json.dumps(export(args.campaign,args.output)))

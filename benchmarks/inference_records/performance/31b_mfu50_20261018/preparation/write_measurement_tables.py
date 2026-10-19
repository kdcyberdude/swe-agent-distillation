"""Export the closed short-screen measurements with explicit timing denominators."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import metric

source=HERE/'request_pipeline_closed_audit_v2.json';audit=json.loads(source.read_text())
assert audit['short_screen_passed']
directory=Path(audit['run'])/'request_pipeline_screen';rows=[];devices=[]
for phase,measurement in audit['measurements'].items():
    first=json.loads((directory/(phase+'_before.metrics.json')).read_text())['metrics']
    last=json.loads((directory/(phase+'_after.metrics.json')).read_text())['metrics']
    replies=[json.loads(line) for line in (directory/'responses.jsonl').read_text().splitlines() if json.loads(line)['phase']==phase]
    assert len(replies)==19
    prefill=metric(last,'request_prefill_time_seconds_sum')-metric(first,'request_prefill_time_seconds_sum')
    decode=metric(last,'request_decode_time_seconds_sum')-metric(first,'request_decode_time_seconds_sum')
    assert metric(last,'request_prefill_time_seconds_count')-metric(first,'request_prefill_time_seconds_count')==19
    assert metric(last,'request_decode_time_seconds_count')-metric(first,'request_decode_time_seconds_count')==19
    board=measurement['power_energy'];hardware=measurement['hardware']
    rows.append(dict(phase=phase,measured_seconds_excluding_warmup=measurement['wall_seconds'],
        useful_BF16_reference_MFU_pct=measurement['useful_BF16_reference_MFU_pct'],
        uncached_prefill_tokens_per_wall_second=measurement['completed_uncached_prefill_tokens_per_wall_second'],
        output_tokens_per_wall_second=measurement['completed_output_tokens_per_wall_second'],
        decode_queries_per_full_wall_second=measurement['decode_tokens_excluding_first_per_full_wall_second'],
        prefill_tokens_per_summed_server_prefill_second_including_warmup=sum(r['reply']['usage']['prompt_tokens'] for r in replies)/prefill,
        decode_queries_per_summed_server_decode_second_including_warmup=19*127/decode,
        board_mean_watts=board['sum_mean_board_watts'],observed_board_energy_joules=board['observed_power_integral_joules'],
        min_board_power_coverage=board['min_power_coverage'],all_six_DRAM_PCIe_coverage=hardware['all_six_DRAM_PCIe_coverage_passed'],
        aggregate_DRAM_read_GB_s=sum(g['metrics']['DRAM Read Bandwidth [Throughput %]']['mean_GB_s'] for g in hardware['per_gpu'].values()),
        aggregate_DRAM_write_GB_s=sum(g['metrics']['DRAM Write Bandwidth [Throughput %]']['mean_GB_s'] for g in hardware['per_gpu'].values())))
    for gpu,value in hardware['per_gpu'].items():
        metrics=value['metrics'];power=board['per_gpu'][gpu]
        devices.append(dict(phase=phase,gpu=int(gpu),uuid=value['uuid'],DRAM_read_GB_s=metrics['DRAM Read Bandwidth [Throughput %]']['mean_GB_s'],
            DRAM_write_GB_s=metrics['DRAM Write Bandwidth [Throughput %]']['mean_GB_s'],
            PCIe_RX_hardware_percent=metrics['PCIe RX Throughput [Throughput %]']['mean'],
            PCIe_TX_hardware_percent=metrics['PCIe TX Throughput [Throughput %]']['mean'],
            board_mean_watts=power['board_power_watts']['mean'],observed_board_energy_joules=power['board_power_watts']['integral']))
for name,data in [('short_screen_measurements.csv',rows),('short_screen_per_gpu.csv',devices)]:
    with (HERE.parent/name).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
metadata=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    scope='Short matched18-history phases exclude warmup in wall MFU, work and hardware intervals. '
        'Server histogram rates separately cover19calls including each phase warmup, since those metric endpoints surround warmup. '
        'Summed per-request server latency can overlap under concurrency; it is not aggregate wall throughput. '
        'Original600s realADK baseline is a distinct cohort. All rates retain their denominator; no sustained MFU or full-quality promotion.')
(HERE.parent/'short_screen_measurements_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(rows,indent=2))

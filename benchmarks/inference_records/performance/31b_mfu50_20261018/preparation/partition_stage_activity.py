"""Read closed per-stage activity counters; they are not useful MFU or latency."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import weighted


def analyze():
    spec=json.loads((HERE/'partition_spec_v1.json').read_text());proof=json.loads((HERE/'partition_closed_audit_v1.json').read_text())
    if not proof['short_screen_passed']:raise ValueError('Require the closed raw-data audit')
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-heterogeneous-partition-20261018-v1'
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);phases={}
    names={'SMs Active [Throughput %]','SM Issue [Throughput %]','Tensor Active [Throughput %]'}
    for phase in ('partition_before','partition_after'):
        interval=json.loads((run/'partition_screen'/(phase+'.json')).read_text());begin,end=interval['start_monotonic'],interval['end_monotonic'];rows={}
        for path in sorted((run/'performance').glob('*.sqlite')):
            with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as c:
                origin=c.execute('SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0]/1e9
                uuids=dict(c.execute('SELECT id,uuid FROM TARGET_INFO_GPU WHERE id<6'))
                mapping={(t,m):n for t,m,n in c.execute('SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS') if n in names};ids=sorted({m for t,m in mapping});series={key:[] for key in mapping}
                query='SELECT typeId,metricId,timestamp,value FROM GPU_METRICS WHERE metricId IN ('+','.join('?' for _ in ids)+') AND timestamp BETWEEN ? AND ? ORDER BY timestamp'
                for t,m,ns,value in c.execute(query,ids+[int((begin-origin-.2)*1e9),int((end-origin+.2)*1e9)]):
                    if (t,m) in series:series[t,m].append((origin+ns/1e9,value))
                for key,samples in series.items():
                    gpu=key[0]&255
                    if 'GPU-'+uuids[gpu].removeprefix('GPU-')!=spec['serving_gpu_uuids'][gpu]:raise ValueError('Wrong counter GPU identity')
                    value=weighted(samples,begin,end,max_gap=.2)
                    if value['coverage_fraction']<.995:raise ValueError('Incomplete closed activity interval')
                    rows.setdefault(str(gpu),{})[mapping[key]]=value
        if set(rows)!=set(map(str,range(6))) or any(set(v)!=names for v in rows.values()):raise ValueError('Missing stage activity counter')
        phases[phase]=dict(begin_monotonic=begin,end_monotonic=end,per_gpu=rows)
    result=dict(completed_CPU_analysis=True,phases=phases,
        scope='100Hz same-phase device activity counters with complete coverage and physical UUID validation. SM activity includes wait/spin kernels; it is not non-NCCL compute time, occupancy of resident warps, useful MFU, a causal attribution or a hardware bound. No Nsight clock metric is interpreted here.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),HERE/'partition_closed_audit_v1.json',*sorted((run/'performance').glob('*.sqlite'))]})
    output=HERE/'partition_stage_activity_v1.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)
    return result


if __name__=='__main__':analyze()

"""Read closed same-phase clocks without changing published-reference MFU."""
import csv
import hashlib
import json
from pathlib import Path

from clock_sensitivity import REFERENCE_MHZ,REFERENCE_TFLOPS,scaled_peak

HERE=Path(__file__).resolve().parent


def analyze():
    path=HERE/'partition_closed_audit_v1.json';audit=json.loads(path.read_text())
    if not audit['short_screen_passed']:raise ValueError('Require the closed raw-data audit')
    spec=json.loads((HERE/'partition_spec_v1.json').read_text())
    job=HERE.parents[4]/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-heterogeneous-partition-20261018-v1'
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);csv_path=run/'performance/boards.csv'
    with csv_path.open() as stream:rows=list(csv.DictReader(stream))
    phases={}
    for phase,measurement in audit['measurements'].items():
        interval=json.loads((run/'partition_screen'/(phase+'.json')).read_text());start,end=interval['start_monotonic'],interval['end_monotonic'];devices=[]
        for uuid,reference in zip(spec['serving_gpu_uuids'],REFERENCE_MHZ,strict=True):
            samples=[int(r['sm_clock_mhz']) for r in rows if r['uuid']==uuid and r['sm_clock_mhz'] and start<=float(r['monotonic_seconds'])<=end]
            if not samples:raise ValueError('Missing same-phase SM clocks')
            devices.append(dict(uuid=uuid,samples=len(samples),maximum_sampled_SM_MHz=max(samples),capacity_SM_MHz=max(reference,max(samples))))
        capacity=scaled_peak([r['capacity_SM_MHz'] for r in devices]);published=measurement['useful_BF16_reference_MFU_pct']
        assert capacity>=sum(REFERENCE_TFLOPS)
        phases[phase]=dict(published_reference_MFU_pct=published,constant_clock_scaled_capacity_TFLOPs=capacity,
            MFU_sensitivity_pct=published*sum(REFERENCE_TFLOPS)/capacity,per_gpu=devices)
    report=dict(completed_CPU_analysis=True,phases=phases,published_reference_peak_TFLOPs=sum(REFERENCE_TFLOPS),
        full_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Secondary sensitivity only. Hold each GPU capacity at its maximum sampled same-phase SM clock, floored at published reference clock. '
            'Idle clocks never reduce the denominator. Maxima may not coincide and sampling may miss transients. This is not a measured arithmetic ceiling. '
            'The original published BF16/FP32-accumulate MFU, workload and quality objectives remain unchanged.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,csv_path,HERE/'partition_spec_v1.json',Path(__file__).resolve())})
    output=HERE/'partition_clock_sensitivity_v1.json';output.write_text(json.dumps(report,indent=2)+'\n');print(output)
    return report


if __name__=='__main__':analyze()

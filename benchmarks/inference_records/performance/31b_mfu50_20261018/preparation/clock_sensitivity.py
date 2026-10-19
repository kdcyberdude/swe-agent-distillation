"""Clock-capacity sensitivity for a closed screen; preserve published-reference MFU."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REFERENCE_TFLOPS=(209.5,209.5,165.2,165.2,165.2,209.5)
REFERENCE_MHZ=(2407,2407,2520,2520,2520,2407)


def scaled_peak(clocks):
    if len(clocks)!=6 or any(v<=0 for v in clocks):raise ValueError('Require six positive SM clocks')
    return sum(peak*clock/rated for peak,clock,rated in zip(REFERENCE_TFLOPS,clocks,REFERENCE_MHZ))


def analyze():
    audit=HERE/'request_pipeline_closed_audit_v2.json';proof=json.loads(audit.read_text());run=Path(proof['run'])
    csv_path=run/'performance/boards.csv'
    with csv_path.open() as stream:rows=list(csv.DictReader(stream))
    spec=json.loads((HERE/'request_pipeline_spec_v2.json').read_text());uuids=spec['serving_gpu_uuids'];phases={}
    for phase in ('native_before','isolated6','native_after'):
        path=run/'request_pipeline_screen'/(phase+'.json');window=json.loads(path.read_text());begin,end=window['start_monotonic'],window['end_monotonic']
        per_gpu=[]
        for uuid in uuids:
            samples=[int(row['sm_clock_mhz']) for row in rows if row['uuid']==uuid and row['sm_clock_mhz'] and begin<=float(row['monotonic_seconds'])<=end]
            if not samples:raise ValueError('Missing interval SM clock sample')
            per_gpu.append(dict(uuid=uuid,samples=len(samples),minimum_SM_MHz=min(samples),maximum_SM_MHz=max(samples)))
        peak=scaled_peak([r['maximum_SM_MHz'] for r in per_gpu]);published=proof['measurements'][phase]['useful_BF16_reference_MFU_pct']
        phases[phase]=dict(per_gpu=per_gpu,published_reference_peak_TFLOPs=sum(REFERENCE_TFLOPS),published_reference_MFU_pct=published,
            constant_peak_scaled_to_each_GPU_observed_max_SM_TFLOPs=peak,
            MFU_sensitivity_pct_at_observed_max_clock_capacities=published*sum(REFERENCE_TFLOPS)/peak)
    report=dict(completed_CPU_analysis=True,promoted=False,phases=phases,
        scope='Primary metric remains the original published denseBF16/FP32accumulate reference MFU. Secondary sensitivity only: scale each device reference peak by its maximum sampled SM clock in the same phase and hold that capacity constant over full wall time. Maxima need not coincide and5Hz sampling may miss faster transients. Not a measured arithmetic ceiling. Idle/downclock samples never reduce the denominator or inflate the metric. No objective threshold, workload or quality gate is changed.',
        published_reference_NVIDIA_boost_MHz=list(REFERENCE_MHZ),
        source='https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (audit,csv_path,HERE/'request_pipeline_spec_v2.json',Path(__file__).resolve())})
    (HERE/'short_screen_clock_sensitivity_v1.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({phase:{k:v for k,v in values.items() if k!='per_gpu'} for phase,values in phases.items()},indent=2))
    return report


if __name__=='__main__':
    assert abs(scaled_peak(REFERENCE_MHZ)-1124.1)<1e-9
    assert abs(scaled_peak([2*v for v in REFERENCE_MHZ])-2248.2)<1e-9
    analyze()

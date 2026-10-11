"""Closed same-row BF16 endpoint differences; no GPU or model reads."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-layer0-norm-endpoint-reference-v1'
PREP=HERE/'baseline32k-large-grpo-layer0-norm-endpoint-PREP-v1.json'
OUTPUT=HERE/'baseline32k-large-grpo-layer0-norm-endpoint-readout-v1.json'
def read(path):return json.loads(path.read_text())
def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def floating(word):return struct.unpack('<f',struct.pack('<I',word<<16))[0]
def ordered(word):return 0x8000-(word&0x7fff) if word&0x8000 else 0x8000+word
def compare(actual,reference):
    steps=[abs(ordered(a)-ordered(b)) for a,b in zip(actual,reference)]
    errors=[floating(a)-floating(b) for a,b in zip(actual,reference)];ranked=sorted(steps)
    return dict(elements=5376,exact_bits=sum(a==b for a,b in zip(actual,reference)),
        mean_abs=sum(abs(x) for x in errors)/5376,max_abs=max(abs(x) for x in errors),
        relative_L2=math.sqrt(sum(x*x for x in errors)/sum(floating(b)**2 for b in reference)),
        BF16_lattice_P50=ranked[2688],BF16_lattice_P90=ranked[4838],BF16_lattice_P99=ranked[5322],
        BF16_lattice_max=ranked[-1],BF16_steps_at_most={str(n):sum(x<=n for x in steps) for n in (0,1,2,4,8,16)},
        top_abs=[dict(dimension=i,actual=floating(actual[i]),reference=floating(reference[i]),absolute_error=abs(errors[i]),BF16_steps=steps[i])
            for i in sorted(range(5376),key=lambda i:abs(errors[i]),reverse=True)[:8]],
        scope='Separate BF16 encoding-distance diagnostic, not an acceptance threshold; near-zero lattice distances can be misleading.')
def main():
    receipt=read(JOB/'receipt.json');job=read(JOB/'job.json');prep=read(PREP)
    assert type(receipt['exit_code']) is int and job['source_sha256'][str(PREP)]==ref(PREP)['sha256']
    evidence=[JOB/'receipt.json',JOB/'job.json',PREP,Path(__file__).resolve()]
    value=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_queue_exit_code=receipt['exit_code'],
        actual_queue_seconds=receipt['wall_seconds'],finished_UTC=receipt['finished_utc'],
        native_compiled_actor_operand_measured=False,wholemodel_q_cause_proved=False,
        derivative_qualified=False,training_quality_qualified=False,optimizer_steps=0,new_rollouts=0,useful_MFU=None)
    result=JOB/'worker/worker.result.json';report_path=JOB/'worker/norm-endpoints.json'
    if not result.exists() or not report_path.exists() or not read(result).get('passed'):
        result=JOB/'worker/worker.result.json';summary=JOB/'worker/summary.json'
        value.update(endpoint_result_measured=False,pairwise_BF16=None,
            failure=read(result).get('error') if result.exists() else read(summary).get('error') if summary.exists() else None)
        evidence.extend(path for path in (result,summary) if path.exists())
    else:
        worker=read(result);report=read(report_path)
        assert worker['fixture']==prep['fixture'] and worker['physical_gpu']==1 and worker['execution']==prep['execution']
        assert worker['endpoint_result']==ref(report_path) and report['policy']==prep['policy']
        vectors={}
        for name,row in report['endpoints'].items():
            raw=bytes.fromhex(report['BF16_output_hex'][name]);assert len(raw)==10752 and hashlib.sha256(raw).hexdigest()==row['output_BF16_sha256']
            vectors[name]=struct.unpack('<5376H',raw)
            assert all(math.isfinite(floating(word)) for word in vectors[name])
        value.update(endpoint_result_measured=True,actual_worker_passed=True,actual_outer_queue_passed=receipt['exit_code']==0,
            endpoint_reference_screen_pass=report['endpoint_screen_pass'],
            declared_reference_errors=report['endpoints'],FP32_oracle_vs_CPU_FP64=report['FP32_oracle_vs_CPU_FP64'],
            pairwise_BF16={name:compare(vectors['original_C'],vectors[name]) for name in ('native_IR_proxy','stock_HF')},
            interpretation='Same represented row and directscale isolated the endpoint rounding differences. NativeIR is an eager source-body proxy; actual compiled native pre-QKV row/output and whole q cause remain unknown.')
        evidence.extend((JOB/'worker/worker.result.json',JOB/'worker/summary.json',report_path))
    value['evidence']=[ref(path) for path in evidence]
    with OUTPUT.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(output=ref(OUTPUT),queue_exit_code=value['actual_queue_exit_code'],endpoint_result_measured=value['endpoint_result_measured'])))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-readout',action='store_true')
    if parser.parse_args().closed_readout:main()
    else:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')

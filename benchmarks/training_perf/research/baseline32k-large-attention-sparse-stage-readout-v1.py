"""Read one closed sparse stage capture and validate its bounded output bytes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-sparse-stage-'
LABEL='baseline32k-large-attention-sparse-stage1924-AD102-v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


def ref(path):
    if not path.is_file() or path.stat().st_size>2**20: raise ValueError('Compact closed metadata only')
    raw=path.read_bytes()
    if len(raw)>2**20: raise ValueError('Bounded metadata read')
    return json.loads(raw),dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest())


def run(destination):
    receipt,receipt_ref=ref(JOB/'receipt.json')
    if receipt['label']!=LABEL or not receipt['finished_utc']: raise ValueError('Actual closed receipt; no polling')
    job,job_ref=ref(JOB/'job.json');launch,launch_ref=ref(JOB/'launch.json')
    output=JOB/'worker'
    if (receipt['command']!=launch['command'] or
        receipt['command']!=[s.replace('{output}',str(output)) for s in job['command']] or
        launch['job_sha256']!=job_ref['sha256'] or launch['source_sha256']!=job['source_sha256']):
        raise ValueError('Exact actual source/command identity')
    packet,packet_ref=ref(HERE/(PREFIX+'admitted-v1.json'))
    if job['source_sha256'].get(packet_ref['path'])!=packet_ref['sha256']: raise ValueError('Actual protected packet')
    result=dict(closed=True,actual_queue_exit_code=receipt['exit_code'],queue_receipt=receipt_ref,
        actual_job=job_ref,actual_launch=launch_ref,actual_packet=packet_ref,
        finished_UTC=receipt['finished_utc'],wall_seconds=receipt['wall_seconds'],
        root_attempt=packet['root_admission']['attempt_id'],reserved_gpus=list(range(6)),active_GPU=2,
        capture_complete=False,numerical_qualified=False,timing_qualified=False,training_quality_qualified=False,
        useful_MFU=None,scope='Native sparse diagnostic; CPU copies and observer work are not training performance.')
    if (output/'summary.json').is_file():
        summary,evidence=ref(output/'summary.json');result.update(controller_summary=evidence,
            controller_passed=summary['passed'],controller_error=summary.get('error'))
    if (output/'worker.result.json').is_file():
        worker,evidence=ref(output/'worker.result.json')
        if worker['root_attempt']!=result['root_attempt'] or worker['fixture_manifest']!=packet['fixture_manifest']:
            raise ValueError('Exact native worker attempt and inputs')
        result.update(worker_result=evidence,worker_passed=worker['passed'],worker_error=worker.get('error'),
            cleanup_error=worker.get('cleanup_error'),worker_stage_capture_complete=worker.get('native_sparse_stage_capture_complete'),
            diagnostic_screen_pass=worker.get('diagnostic_screen_pass'))
    path=output/'global1924.result.json'
    if path.is_file():
        operation,op_ref=ref(path);manifest,m_ref=ref(Path(operation['captured_manifest']['path']))
        if (operation['captured_manifest']!=m_ref or operation['status']!='native_sparse_stage_capture_complete' or
            operation['capture_contract']!=packet['native_sparse_stage_capture'] or
            manifest['capture_contract']!=packet['native_sparse_stage_capture'] or
            manifest['completed'] is not True or manifest['native_calls_completed']!=dict(FW=1,VJP=1) or
            manifest['fixture_receipt']['metadata']!=packet['fixture_metadata']):
            raise ValueError('Actual complete unchanged native stage capture')
        payload=manifest['payload'];payload_path=Path(payload['path'])
        if payload_path!=output/'native-stages/payload.bin' or payload_path.stat().st_size!=payload['bytes'] or payload['bytes']>32*2**20:
            raise ValueError('Bounded actual captured output')
        raw=payload_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=payload['sha256']: raise ValueError('Actual represented stage bytes')
        fields=[r for row in manifest['rows'] for r in row['tensors'].values()]+list(manifest['retained_native_KV'].values())
        spans=[]
        for field in fields:
            first,count=field['offset'],field['bytes'];spans.append((first,first+count))
            if not 0<=first<first+count<=len(raw) or hashlib.sha256(raw[first:first+count]).hexdigest()!=field['sha256']:
                raise ValueError('Every represented stage plane identity')
        ordered=sorted(spans)
        if ordered[0][0]!=0 or ordered[-1][1]!=len(raw) or any(a[1]!=b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Complete nonoverlapping captured field coverage')
        result.update(capture_complete=True,operation_result=op_ref,manifest=m_ref,payload=payload,
            captured_rows=len(manifest['rows']),captured_fields=len(fields),payload_sha256_verified=True,
            native_ledger=manifest['original_native_ledger'],original_calls_completed=manifest['native_calls_completed'])
    if not destination.is_absolute() or destination.parent!=HERE: raise ValueError('New local readout only')
    with destination.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(destination),exit_code=result['actual_queue_exit_code'],
        capture_complete=result['capture_complete'],rows=result.get('captured_rows'),numerical_qualified=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else:run(args.output)

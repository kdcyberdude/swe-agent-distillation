"""Actual Mirage execution inside the frozen native ADK campaign and image."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen

from inference_adk_campaign_10m import run
from inference_adk_qwen_campaign import verify_model,mtp_audit
from gpu_queue import UUIDS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execution_delta(before,after):
    prior={r['uuid']:r for r in before}
    if set(prior)!={r['uuid'] for r in after} or len(prior)!=6:
        raise ValueError('Require all six worker reports with unique GPU UUIDs')
    delta={}
    for row in after:
        old=prior[row['uuid']]
        if row['layers']!=old['layers'] or set(row['hits'])!=set(old['hits']):
            raise ValueError('Mirage bindings changed during the campaign')
        counts={key:value-old['hits'][key] for key,value in row['hits'].items()}
        if any(v<0 for v in counts.values()):
            raise ValueError('Mirage execution counter reset')
        delta[row['uuid']]=counts
    if not any(v>0 for row in delta.values() for v in row.values()):
        raise ValueError('No actual Mirage execution observed across the campaign')
    return delta


def configure(benchmark,bundle):
    original_docker=benchmark.docker_command
    def docker_command(c,prepared,directory,name):
        command=original_docker(c,prepared,directory,name)
        index=command.index('--entrypoint')
        command[index:index]=['-v',f'{bundle}:/mirage:ro','-e','PYTHONPATH=/mirage',
            '-e','ADK_MIRAGE_SPEC=/mirage/spec.json','-e','VLLM_SERVER_DEV_MODE=1']
        return command
    benchmark.docker_command=docker_command
    original=benchmark.campaign
    def campaign(selected,c,directory,worker,**kwargs):
        reports=directory/'mirage';reports.mkdir(exist_ok=False)
        def report(label,audit='0',only=''):
            args=[f'/kaggle/working/mirage/{label}',audit,only]
            payload=json.dumps(dict(method='mirage_report',args=args,timeout=180)).encode()
            before=time.monotonic_ns()
            request=Request(f'http://127.0.0.1:{c["port"]}/collective_rpc',data=payload,
                            headers={'Content-Type':'application/json'})
            with urlopen(request,timeout=190) as response:
                value=json.load(response)
            (reports/(label+'.json')).write_text(json.dumps(dict(before_ns=before,
                after_ns=time.monotonic_ns(),response=value),indent=2)+'\n')
            # Native DP broadcasts utilities but returns only its first engine's
            # result. Every worker writes its own receipt before RPC completion.
            rows=[json.loads(p.read_text()) for p in (reports/label).glob('gpu-*/report.json')]
            expected=set(only.split(',')) if only else {u.removeprefix('GPU-') for u in UUIDS}
            if {r['uuid'] for r in rows}!=expected or len(rows)!=len(expected):
                raise ValueError('Missing a collective worker receipt')
            return rows
        before=report('before')
        summary=original(selected,c,directory,worker,**kwargs)
        after=report('after')
        delta=execution_delta(before,after)
        active=','.join(uuid for uuid,counts in delta.items() if any(v>0 for v in counts.values()))
        report('actual_inputs','1',active)
        (reports/'execution.json').write_text(json.dumps(dict(passed=True,delta=delta,
            scope='Reports bracket the measured campaign and bounded task cleanup. Device counters observe CUDA graph replays. Audits run after the window on last real B1 inputs of active workers only. No functional quality or performance promotion.'),indent=2)+'\n')
        return summary
    benchmark.campaign=campaign


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=json.loads(args.spec.read_text())
    mirage=spec['mirage'];bundle=Path(mirage['bundle'])
    for key in ('operation_qualification','baseline_readout'):
        if sha(Path(mirage[key]))!=mirage[key+'_sha256']:
            raise ValueError('Mirage prerequisite changed: '+key)
    baseline=json.loads(Path(mirage['baseline_readout']).read_text())
    if not (baseline.get('valid_10minute_workload') and baseline['seconds']==600) or baseline['image_id']!=spec['image_id']:
        raise ValueError('Require the validated native baseline and identical serving image')
    for name,digest in mirage['files_sha256'].items():
        if sha(bundle/name)!=digest:
            raise ValueError('Frozen Mirage runtime changed: '+name)
    if 'qwen' in spec:
        (args.output.parent/'model-preflight.json').write_text(json.dumps(verify_model(spec),indent=2)+'\n')
    run(args,spec,configure=lambda benchmark:configure(benchmark,bundle))
    location=json.loads((args.output/'campaign_location.json').read_text())
    if 'qwen' in spec:
        audit=mtp_audit(Path(location['directory'])/'performance/server_metrics.jsonl')
        (args.output/'mtp_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        if not audit['passed']:
            raise ValueError('MTPk4 must actually draft with all four counter positions')

"""Short serving dispatch audit, separate from the ADK benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen

import inference_adk_campaign as native
from inference_adk_mirage_campaign import configure


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def requests(selected,config,directory,worker,*,clock,sampling=None):
    started=clock();root=directory/'serving_probe';root.mkdir(exist_ok=False)
    with (root/'requests.jsonl').open('w') as calls,(root/'responses.jsonl').open('w') as replies:
        ranks=range(config.get('data_parallel',1))
        for rank in ranks:
            payload=dict(model=config['model'],messages=[dict(role='user',content='Give a numbered list of the first twenty prime numbers.')],
                         temperature=0.,seed=42,max_tokens=64,stream=False)
            payload.update(sampling or {})
            before=time.monotonic_ns()
            calls.write(json.dumps(dict(rank=rank,before_ns=before,payload=payload))+'\n');calls.flush()
            request=Request(f'http://127.0.0.1:{config["port"]}/v1/chat/completions',data=json.dumps(payload).encode(),
                            headers={'Content-Type':'application/json','X-data-parallel-rank':str(rank)})
            with urlopen(request,timeout=60) as response:reply=json.load(response)
            if not reply.get('choices') or reply.get('usage',{}).get('completion_tokens',0)<2:
                raise ValueError('Each replica must execute real decode tokens')
            replies.write(json.dumps(dict(rank=rank,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');replies.flush()
    summary=dict(diagnostic=True,valid_20minute_workload=False,ADK_actor_executed=False,requests=len(ranks),
        measured_minutes=(clock()-started)/60,scope='One independent short request per native DP rank; real decode and post-request actual-input audit. Not a task-quality test or20minute measurement.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def run(args,spec):
    mirage=spec['mirage'];bundle=Path(mirage['bundle'])
    for key in ('operation_qualification','baseline_readout'):
        if sha(Path(mirage[key]))!=mirage[key+'_sha256']:raise ValueError('Mirage prerequisite changed')
    baseline=json.loads(Path(mirage['baseline_readout']).read_text())
    if not baseline['valid_20minute_workload'] or baseline['image_id']!=spec['image_id']:
        raise ValueError('Preserve the measured native image and operation qualification')
    for name,digest in mirage['files_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Frozen Mirage bundle changed')
    proof=Path(spec['dispatch_cpu_proof'])
    if sha(proof)!=spec['dispatch_cpu_proof_sha256'] or not json.loads(proof.read_text())['passed']:
        raise ValueError('Require the CPU dispatch/ABI check')
    def setup(benchmark):
        def short(*args,**kwargs):return requests(*args,sampling=spec.get('probe_sampling'),**kwargs)
        benchmark.campaign=short
        configure(benchmark,bundle)
    # Reuse admission/container/cleanup guards and the exact prepared serving
    # inputs. This diagnostic does not invoke the1200second metrics observer.
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)
    location=json.loads((args.output/'campaign_location.json').read_text());directory=Path(location['directory'])
    audit=json.loads((directory/'mirage/execution.json').read_text())
    if not audit['passed']:raise ValueError('Require actual kernel execution and real-input numerical audit')
    (args.output/'serving_probe_completion.json').write_text(json.dumps(dict(passed=True,valid_20minute_workload=False,
        directory=str(directory),scope='Short serving integration only; no context-capacity, model-quality or speed claim. Original prepared serving settings preserved. Independent requests do not change RNG in future fresh20minute runs.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

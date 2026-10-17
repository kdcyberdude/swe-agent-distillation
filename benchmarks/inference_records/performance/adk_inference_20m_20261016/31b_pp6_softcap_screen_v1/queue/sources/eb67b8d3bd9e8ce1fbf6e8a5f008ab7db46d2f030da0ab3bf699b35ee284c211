"""Short same-engine PP6 native/Mirage/native screen after native full quality."""
import argparse
import copy
import json
import math
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_functional as original
import inference_adk_campaign_10m as native
import inference_adk_31b_qualified_native_10m as qualified_native
from inference_adk_metrics import parse_metrics
from inference_adk_mirage_campaign_10m import configure as mirage_configure
from inference_adk_request_screen import matched,post,sha

WORKER='inference_mirage_softcap_pp6_worker.PP6SoftcapMirageWorker'


def contract(spec):
    settings=copy.deepcopy(spec);flags=settings['overrides']['vllm_extra_args']
    if flags.count('--worker-cls')!=1 or flags[flags.index('--worker-cls')+1]!=WORKER:
        raise ValueError('Require the CPU-checked PP6 selected-softcap worker')
    index=flags.index('--worker-cls');del flags[index:index+2]
    original.contract(settings)
    path=Path(spec['native_full_quality'])
    if sha(path)!=spec['native_full_quality_sha256']:
        raise ValueError('Native full-quality audit changed')
    audit=json.loads(path.read_text())
    if not (audit['completed'] and audit['full_corpus_complete'] and audit['full_quality_qualified'] and
            audit['unique_full_examples']==1501 and audit['one_global_inflight_request_verified'] and
            audit['actual_canonical_six_UUID_mapping_verified'] and audit['zero_preemptions']):
        raise ValueError('Require complete independently audited native B1 quality first')
    path=Path(spec['native_full_spec']);baseline=json.loads(path.read_text())
    if audit['source_sha256'].get(str(path))!=sha(path):
        raise ValueError('Native full-quality configuration is not bound by its audit')
    actual=copy.deepcopy(settings['overrides']);expected=copy.deepcopy(baseline['overrides'])
    actual.pop('port');expected.pop('port')
    if (actual!=expected or spec['serving_gpu_uuids']!=baseline['serving_gpu_uuids'] or
            spec['data_sha256']!=baseline['data_sha256'] or spec['image_id']!=baseline['image_id']):
        raise ValueError('Preserve the complete qualified native serving configuration')
    bundle=Path(spec['mirage']['bundle'])
    for name,digest in spec['mirage']['files_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Selected-softcap runtime changed')
    path=Path(spec['data'])
    if sha(path)!=spec['data_sha256']:raise ValueError('Original actor histories changed')
    data=json.loads(path.read_text())
    if len(data['sessions'])!=6 or any(len(s['turns'])!=3 or any(
            len(t['prompt_token_ids'])+128>32768 for t in s['turns']) for s in data['sessions']):
        raise ValueError('Require original six growing32K histories')
    return data


def selector(port,enabled,uuids):
    reply=post(port,'collective_rpc',dict(method='mirage_softcap_set',args=[enabled],timeout=180))
    rows=reply['results'];expected={u.removeprefix('GPU-') for u in uuids}
    if len(rows)!=6 or {r['uuid'] for r in rows}!=expected:
        raise ValueError('Require six unique actual PP6 worker UUIDs')
    for row in rows:
        rank=row['rank']
        if (type(rank) is not int or not 0<=rank<6 or row['uuid']!=uuids[rank].removeprefix('GPU-') or
                row['worker_class']!='PP6SoftcapMirageWorker' or row['enabled'] is not enabled or
                row['eligible_layers']!=int(rank==5) or type(row['hits']) is not int or row['hits']<0):
            raise ValueError('Require original PP6 mapping and output-stage-only selected softcap')
    return rows


def dispatch(before,after,enabled):
    old={r['uuid']:r for r in before};delta={}
    for row in after:
        prior=old[row['uuid']]
        if (row['rank'],row['eligible_layers'])!=(prior['rank'],prior['eligible_layers']):
            raise ValueError('Worker binding changed during phase')
        count=row['hits']-prior['hits'];delta[row['uuid']]=count
        if count<0 or (count<=0 if enabled and row['rank']==5 else count!=0):
            raise ValueError('Require native-zero and candidate-output-stage-positive device counters')
    return delta


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());folder=directory/'pp6_softcap_screen';folder.mkdir()
    phases={};execution={};port=config['port'];began=clock()
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as reply:raw=reply.read().decode()
        values=parse_metrics(raw);path=folder/(label+'.metrics.json')
        path.write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Missing or nonzero preemption counter')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase,enabled in [('native_before',False),('mirage',True),('native_after',False)]:
            before=selector(port,enabled,spec['serving_gpu_uuids'])
            (folder/(phase+'.selector_before.json')).write_text(json.dumps(before,indent=2)+'\n')
            metrics(phase+'_before');rows=[]
            # Each phase retains one identical warmup outside its measured18 requests.
            for n,(i,t) in enumerate([(0,0)]+[(i,t) for t in range(3) for i in range(6)]):
                prompt=data['sessions'][i]['turns'][t]['prompt_token_ids']
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                requests.write(json.dumps(dict(phase=phase,warmup=n==0,session=i,turn=t,payload=payload))+'\n');requests.flush()
                if n==1:start=clock()
                before_ns=time.monotonic_ns();reply=post(port,'v1/completions',payload)
                row=dict(phase=phase,warmup=n==0,session=i,turn=t,before_ns=before_ns,after_ns=time.monotonic_ns(),reply=reply)
                responses.write(json.dumps(row)+'\n');responses.flush()
                choice=original.choices(reply,[prompt],128)[0];logs=choice['logprobs']['top_logprobs']
                if (len(choice['token_ids'])!=128 or len(logs)!=128 or any(len(v)!=5 or any(
                        not math.isfinite(x) for x in v.values()) for v in logs)):
                    raise ValueError('Require complete fixed128/top5/uncached original history work')
                if n:rows.append(row)
            elapsed=clock()-start;metrics(phase+'_after');after=selector(port,enabled,spec['serving_gpu_uuids'])
            (folder/(phase+'.selector_after.json')).write_text(json.dumps(after,indent=2)+'\n')
            execution[phase]=dispatch(before,after,enabled)
            phases[phase]=dict(responses=rows,wall_seconds=elapsed)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
    before,candidate,after=(phases[k] for k in ('native_before','mirage','native_after'))
    passed=all(matched(before['responses'],p['responses']) and all(
        a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and
        a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason']
        for a,b in zip(before['responses'],p['responses'],strict=True)) for p in (candidate,after))
    ratio=min(before['wall_seconds'],after['wall_seconds'])/candidate['wall_seconds'] if passed else None
    result=dict(completed=True,promoted=False,paired_frozen_screen_passed=passed,conservative_throughput_ratio=ratio,
        phase_wall_seconds={k:p['wall_seconds'] for k,p in phases.items()},device_counter_delta=execution,
        measured_responses=54,warmup_responses=3,measured_minutes=(clock()-began)/60,
        full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        scope='Short selected exactBF16 softcap integration/speed screen only: originalPP6/B1/QAT/engine42/32K/APCoff/compileddefaults, six real growing histories and native/Mirage/native selectors. Nativezero/GPU5positive actual counters required; exact tokens/text/finish/top5/5e-4/uncachedwork/rawzero-preemptions. Observer separately audits actual nativeBF16/F64 after phases. Neither full candidate functional quality, final600s nor persistent model megakernel qualification.')
    (folder/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not passed:raise ValueError('PP6 selected-softcap frozen model screen failed')
    return result


def run(args,spec):
    contract(spec)
    cache=None
    if 'compile_cache' in spec:
        baseline=copy.deepcopy(spec);flags=baseline['overrides']['vllm_extra_args'];i=flags.index('--worker-cls');del flags[i:i+2]
        cache=qualified_native.contract(baseline)
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        mirage_configure(benchmark,Path(spec['mirage']['bundle']))
        qualified_native.configure(benchmark,spec['serving_gpu_uuids'],cache)
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

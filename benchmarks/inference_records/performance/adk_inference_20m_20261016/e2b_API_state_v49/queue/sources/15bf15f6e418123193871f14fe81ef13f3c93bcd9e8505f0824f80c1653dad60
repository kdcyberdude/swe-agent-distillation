"""Short native eager/engine42 B1 canary for both retained E2B API losses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.request import urlopen

import inference_adk_e2b_batch_control as original
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha
from inference_quality import numeric_answer

INDICES=[408,85,68,51,34,17]


def actual_workers(uuids):
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'],text=True,timeout=10);rows=[]
    for line in raw.splitlines():
        uuid,pid,name=[v.strip() for v in line.split(',')]
        if uuid not in uuids:continue
        rank=uuids.index(uuid)
        if name!='VLLM::EngineCore_DP'+str(rank):raise ValueError('Actual dense DP engine mapping differs')
        rows.append(dict(rank=rank,uuid=uuid,pid=int(pid),name=name))
    if len(rows)!=6 or {r['rank'] for r in rows}!=set(range(6)):raise ValueError('Require all six actual dense DP engines')
    return rows


def screen(selected,config,directory,worker,*,clock,spec,context):
    data,inputs,stock,scores=context;byindex={r['index']:r for r in inputs if r['dataset']=='gsm8k'}
    if any(not scores['gsm8k',i] for i in INDICES):raise ValueError('Keep all six original-correct canary cases')
    folder=directory/'eager_canary';folder.mkdir();began=clock();phases=[];losses=[];lock=threading.Lock()
    (folder/'actual_workers.json').write_text(json.dumps(actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys or any(values[k]!=0 for k in keys):raise ValueError('Require zero actual preemptions')
    metrics('before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            items=[]
            for index in INDICES:
                physical=index%6;rank=spec['serving_gpu_uuids'].index(original.native.UUIDS[physical])
                payload=dict(model=config['model'],prompt=byindex[index]['prompt_token_ids'],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
                item=dict(repeat=repeat,index=index,physical_gpu=physical,rank=rank,payload=payload);items.append(item)
                requests.write(json.dumps(item)+'\n')
            requests.flush()
            if {r['rank'] for r in items}!=set(range(6)):raise ValueError('One request per original sticky engine required')
            def execute(item):
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',item['payload'],item['rank'])
                row=dict(repeat=repeat,index=item['index'],rank=item['rank'],before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:responses.write(json.dumps(row)+'\n');responses.flush()
                return row
            with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(execute,items))
            phases.append(rows)
            for item,row in zip(items,rows,strict=True):
                choice=original.choices(row['reply'],[item['payload']['prompt']])[0];index=item['index'];answer=numeric_answer(choice['text'])
                passed=answer is not None and answer==numeric_answer(data['gsm8k'][index]['answer'])
                grade=dict(repeat=repeat,index=index,native_passed=scores['gsm8k',index],candidate_passed=passed,
                    token_identical_to_original=choice['token_ids']==stock['gsm8k',index]['token_ids'])
                grades.write(json.dumps(grade)+'\n');grades.flush()
                if not passed:losses.append(dict(repeat=repeat,index=index))
            if losses:break
    metrics('after');stable=len(phases)==2 and all(a['reply']['choices'][0]['token_ids']==b['reply']['choices'][0]['token_ids'] and
        a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason']
        for a,b in zip(phases[0],phases[1],strict=True))
    result=dict(completed=True,promoted=False,full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        short_gate_passed=len(phases)==2 and not losses and stable,completed_responses=sum(map(len,phases)),
        repeats_identical=stable,native_correct_candidate_incorrect=losses,measured_minutes=(clock()-began)/60,
        scope='Native eager/engine42/.8/maxseq6/APCoff/originalBF16 only. Same original six-case B1-per-engine concurrent cohort twice; case0 replaced by original-correct408 so both known85/408 losses are covered on original GPUs. Greedy42/natural512/noLP. All original full1501/caps/precision/no-loss requirements remain unchanged; old failures remainbinding. Fresh-engine/cohort/backend differences prevent sole-root-cause attribution. No quality/speed/Mirage promotion from shortgate.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    c=spec['overrides'];f=c['vllm_extra_args']
    if ((c['model'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['context_length'],c['gpu_memory_utilization'])!=
            ('gemma-4-E2B-it',1,1,6,32768,.8) or '--enforce-eager' not in f or f[f.index('--seed')+1]!='42' or
            f[f.index('--max-num-seqs')+1]!='6'):
        raise ValueError('Require only native eager/engine42/maxseq6/original-memory E2B policy')
    path=Path(spec['offline_control']);control=json.loads(path.read_text())
    if (sha(path)!=spec['offline_control_sha256'] or not control['completed'] or not control['zero_request_preemptions'] or
            control['native_correct_candidate_incorrect']):
        raise ValueError('Require the closed original case85 offline control')
    original.screen=screen;original.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

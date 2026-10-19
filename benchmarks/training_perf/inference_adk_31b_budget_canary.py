"""Natural-cap serial quality canary for the passing1K heterogeneous partition."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_prefill_budget_screen as target
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post,sha
from inference_quality import code_answer,datasets,numeric_answer,sandbox

CANARIES=[('gsm8k',i) for i in (85,408,340,*range(828,834))]+[('humaneval',i) for i in range(126,132)]


def verify_steps(useful):
    if not useful or any(r['isolated'] or r['token_budget']!=1024 or not 0<r['total_tokens']<=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in useful):
        raise ValueError('Missing actual native1K-cap/singleton/7slot execution')
    return dict(maximum_actual_scheduled_tokens=max(r['total_tokens'] for r in useful),actual_full_1K_batches_observed=any(r['total_tokens']==1024 for r in useful))


def contract(spec):
    cache=target.contract(spec);path=Path(spec['budget_short_screen'])
    if sha(path)!=spec['budget_short_screen_sha256']:raise ValueError('Closed1K evidence changed')
    proof=json.loads(path.read_text())
    candidate=proof['measurements']['budget1024']
    if (not proof['short_quality_screen_passed'] or not proof['actual_native_1024_batches_verified'] or proof['conservative_gain']<=1
            or candidate['useful_BF16_reference_MFU_pct']<=50 or not candidate['hardware']['all_six_DRAM_PCIe_coverage_passed']
            or candidate['power_energy']['min_power_coverage']<.995):
        raise ValueError('Require original frozen quality and a fully observed candidate interval above50%')
    ref=spec['b1_reference']
    for path,digest in ref['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Qualified B1 reference changed')
    manifest=json.loads(Path(ref['manifest']).read_text())
    if not manifest['native_full_quality_qualified'] or manifest['original_cases']!=1501 or manifest['qualified_B1_correct_cases']!=1458:
        raise ValueError('Preserve all1458 original B1 correct cases')
    grades={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(ref['grades']).read_text().splitlines())}
    if any(grades[key] is not True for key in CANARIES):raise ValueError('Canary must contain original correct cases')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    partition=target.partition;original=partition.original.pipeline.original;began=clock();folder=directory/'budget_canary';folder.mkdir()
    data=datasets(spec);inputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
    stock={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['b1_reference']['outputs']).read_text().splitlines())}
    scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(spec['b1_reference']['grades']).read_text().splitlines())}
    losses=[];unstable=[];previous={};count=0
    (folder/'actual_workers.json').write_text(json.dumps(partition.original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    temporary=directory/'request_pipeline_mode.tmp';temporary.write_text(json.dumps(dict(phase='quality_canary',isolated=False,token_budget=1024)));temporary.replace(directory/'request_pipeline_mode.json')
    def placement(name):
        value=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n');partition.verify_placement(value['results'],spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Require zero raw preemptions')
    placement('placement_before');metrics('before')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            for kind,index in CANARIES:
                key=kind,index;prompt=inputs[key]['prompt_token_ids'];count+=1
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=original.CAPS[kind],return_token_ids=True)
                requests.write(json.dumps(dict(call=count,repeat=repeat,dataset=kind,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                responses.write(json.dumps(dict(call=count,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush()
                choice=original.choices(reply,[prompt],original.CAPS[kind])[0];exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
                if exact:passed=scores[key]
                elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
                else:
                    answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
                grade=dict(call=count,repeat=repeat,dataset=kind,index=index,native_B1_passed=scores[key],candidate_passed=bool(passed),native_B1_tokens_and_text_identical=exact)
                grades.write(json.dumps(grade)+'\n');grades.flush()
                if scores[key] and not passed:losses.append(dict(dataset=kind,index=index))
                if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):unstable.append(dict(dataset=kind,index=index))
                previous[key]=choice
                if losses or unstable:break
            if losses or unstable:break
    metrics('after');placement('placement_after')
    useful=[r for r in map(json.loads,(directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase']=='quality_canary' and r['total_tokens']]
    execution=verify_steps(useful)
    end=clock();tail=wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result=dict(completed=True,promoted=False,budget_exhausted=False,short_canary_passed=count==30 and not losses and not unstable,
        completed_responses=count,native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,
        full_quality_qualified=False,sustained_50pct_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(end-began)/60,
        quality_start_monotonic=began,quality_end_monotonic=end,board_tail=tail,
        **execution,
        scope='15 original B1 correct cases twice, serial native1K/heterogeneousPP/greedy42 with original512/1024 natural caps. '
            'Includes GSM85/408/340 and original six math/code companions. Stop on first correct-case loss or unstable repeat. '
            'Labels/tests stay host-side. No full1501/no-loss, sustained600s or general quality qualification.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        target.configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    target.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

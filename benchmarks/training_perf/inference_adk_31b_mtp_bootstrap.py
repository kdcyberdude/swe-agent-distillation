"""Private31B PP6 native MTP initialization/public-repeat proof, not promotion."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_natural_pipeline as base
import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,post,sha
from inference_quality import datasets,numeric_answer

CASES=(85,408,340,831)
EXTENSION='inference_31b_mtp_worker.MtpWorkerExtension'


def validate_runtime(rows,*,after):
    if len(rows)!=6 or {r['rank'] for r in rows}!=set(range(6)):
        raise ValueError('Require all six actual pipeline ranks')
    for row in rows:
        if row['runner_module']!='vllm.v1.worker.gpu.model_runner' or not row['embedding_hook_installed'] or not row['standard_verifier_body_unmodified']:
            raise ValueError('Native V2/guarded sharing/standard verifier differs')
        if row['rank']!=5:
            if row['last_PP'] or row['speculator'] is not None:raise ValueError('Only the last PP rank may own the drafter')
            continue
        if (not row['last_PP'] or row['speculator']!='Gemma4Speculator' or row['method']!='mtp' or row['drafts']!=1 or
                row['rejection_method']!='standard' or row['target_quantization']!='compressed-tensors' or
                row['target_dtype']!='torch.bfloat16' or row['draft_dtype']!='torch.bfloat16' or row['draft_quantization'] is not None):
            raise ValueError('Preserve original QAT target, BF16 target/draft and native one-token MTP standard verification')
        embedding=row['embedding']
        if (not embedding['shared_native_target_embedding'] or embedding['target_embedding_shape']!=[262144,5376] or
                embedding['draft_head_shape']!=[262144,1024] or not embedding['assistant_own_output_head_preserved'] or
                embedding['extra_embedding_weight_bytes']!=0):raise ValueError('Native target sharing or original draft head differs')
        donors=row['kv_sharing_targets']
        if len(donors)!=4 or any(not v or not v.endswith(f'.layers.{i}.self_attn.attn') for v,i in zip(donors,(58,58,58,59),strict=True)):
            raise ValueError('Draft did not share the correct local58/full59 native target KV caches')
        if after and any(row['observer_calls'][k]<=0 for k in ('propose','verify')):
            raise ValueError('Require successful actual native proposal and verification after reset')


def configure(benchmark,spec,cache):
    base.policy.base.configure(benchmark,spec,cache,policy=base.policy.POLICY,extension=EXTENSION)
    normalize=benchmark.normalize;docker=benchmark.docker_command
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];i=args.index('--scheduler-cls');del args[i:i+2]
        args+=['--speculative-config',json.dumps(dict(method='mtp',model='/assistant',num_speculative_tokens=1,
            quantization=None,rejection_sample_method='standard'))]
        return value
    def mounted(config,prepared,directory,name):
        command=docker(config,prepared,directory,name);i=command.index('--entrypoint')
        command[i:i]=['--mount','type=bind,src='+spec['assistant_directory']+',dst=/assistant,readonly']
        return command
    benchmark.normalize=configured;benchmark.docker_command=mounted


def screen(selected,config,directory,worker,*,clock,spec):
    began=clock();folder=directory/'mtp_bootstrap';folder.mkdir();ref=spec['b1_reference']
    inputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines())}
    scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(ref['grades']).read_text().splitlines())}
    assert all(scores['gsm8k',i] for i in CASES);data=datasets(spec)['gsm8k'];rows=[];losses=[];unstable=[];previous={}
    (folder/'actual_workers.json').write_text(json.dumps(base.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def observe(name,reset=False):
        placement=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'_placement.json')).write_text(json.dumps(placement,indent=2)+'\n')
        base.policy.verify_policy(placement['results']);base.partition.verify_placement(placement['results'],spec['pp_layer_partition'])
        runtime=post(config['port'],'collective_rpc',dict(method='gemma31b_mtp_witness',timeout=30,kwargs=dict(reset=reset)))
        (folder/(name+'_runtime.json')).write_text(json.dumps(runtime,indent=2)+'\n');validate_runtime(runtime['results'],after=not reset)
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        preempt=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not preempt or any(v!=0 for v in preempt):raise ValueError('Require zero raw preemptions')
    observe('before',True)
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses,(folder/'grades.jsonl').open('w') as grades:
        for repeat in range(2):
            for index in CASES:
                prompt=inputs['gsm8k',index]['prompt_token_ids']
                payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=512,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                call=len(rows)+1;requests.write(json.dumps(dict(call=call,repeat=repeat,index=index,payload=payload))+'\n');requests.flush()
                before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
                row=dict(call=call,repeat=repeat,index=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply);rows.append(row)
                responses.write(json.dumps(row)+'\n');responses.flush();choice=base.original.choices(reply,[prompt],512)[0]
                if not matched([row],[row]) or any(len(v)!=5 for v in choice['logprobs']['top_logprobs']):raise ValueError('Invalid native MTP response/logprobs')
                answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[index]['answer'])
                if not passed:losses.append(dict(dataset='gsm8k',index=index))
                if repeat and (not matched([previous[index]],[row]) or any(
                        previous[index]['reply']['choices'][0][k]!=choice[k] for k in ('text','finish_reason'))):
                    unstable.append(dict(dataset='gsm8k',index=index))
                previous[index]=row
                grades.write(json.dumps(dict(call=call,repeat=repeat,index=index,original_B1_passed=True,public_passed=bool(passed)))+'\n');grades.flush()
                if losses or unstable:break
            if losses or unstable:break
    observe('after');end=clock();base.wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result=dict(completed=True,budget_exhausted=False,promoted=False,initialization_and_native_MTP_proof_passed=len(rows)==8 and not losses and not unstable,
        completed_responses=len(rows),native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,measured_minutes=(end-began)/60,
        full_quality_qualified=False,sustained_50pct_qualified=False,ADK_actor_executed=False,
        scope='One private targetQAT/assistantQAT snapshot, nativePP6/V2/async/one draft/standard verifier. '
              'Only guarded sharing of the existing native embedding module differs. Four original correct math cases '
              'twice, natural512/greedy42, no answers in prompts. Actual native proposals/verification/KV donors/alias '
              'and stable repeated outputs required. No complete QAT pairing, full numerical/public/task-quality or speed/MFU qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    receipt=Path(spec['assistant_receipt'])
    if sha(receipt)!=spec['assistant_receipt_sha256']:raise ValueError('Assistant snapshot receipt changed')
    assistant=json.loads(receipt.read_text());assert assistant['completed'] and assistant['effective_token_ID_mapping_exact']
    assert assistant['directory']==spec['assistant_directory']
    for row in assistant['verified_files']:
        path=Path(spec['assistant_directory'])/row['name']
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
    cache=base.policy.base.contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    if not json.loads((directory/'summary.json').read_text())['initialization_and_native_MTP_proof_passed']:
        raise ValueError('Rejected MTP initialization/public/repeat proof; no successor')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))

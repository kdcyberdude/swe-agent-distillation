"""Paired natural-stop functional corpus; selected Mirage operations only."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from inference_bench import chat_prompt,serialize,sha,write
from inference_quality import code_answer,datasets,indices,numeric_answer,prompt,sandbox
from inference_mirage_qwen_causal import counter_delta
from inference_qwen import CHAT_TEMPLATE_KWARGS,mtp_delta,reasoning_prompt,validate_reasoning
from inference_qwen_quality import sampling as qwen_sampling



def full_contract(spec):
    source=Path(spec['policy'])
    if sha(source)!=spec['policy_sha256']:raise ValueError('Frozen full quality policy changed')
    frozen=json.loads(source.read_text())
    if (spec['datasets']!=frozen['datasets'] or
            [(r['name'],r['count']) for r in spec['datasets']]!=[('gsm8k',1319),('humaneval',164),('retrieval',18)] or
            spec['seeds']!=([42,43] if spec['model']=='qwen' else [42])):
        raise ValueError('Full functional qualification requires every original example and seed')
    config=spec['engine_config']
    if (config['max_model_len']!=32768 or config['dtype']!='bfloat16' or config['kv_cache_dtype']!='auto' or
            not config['enforce_eager'] or config['enable_prefix_caching'] or
            config['compilation_config']!=dict(mode=0,cudagraph_mode=0)):
        raise ValueError('Preserve original precision and frozen eager quality mode')
    if spec['model']=='qwen' and (config['speculative_config']!=dict(method='mtp',num_speculative_tokens=4) or
            config['mamba_ssm_cache_dtype']!='float32'):
        raise ValueError('Preserve original MTP4 and FP32 SSM')


def selection(spec,kind,count,shard):
    if not 0<=shard<spec['shards']:raise ValueError('Invalid frozen shard')
    return [i for i in indices(spec,kind,count) if i%spec['shards']==shard]


def policy(spec,kind,length,seed):
    if spec['model']=='qwen':return qwen_sampling(seed,length)
    return dict(temperature=0.,seed=42,max_tokens=min(dict(gsm8k=512,humaneval=1024,retrieval=128)[kind],32768-length))


def toggle(llm,spec,enabled):
    rows=llm.collective_rpc('mirage_quality_set',args=(enabled,))
    if (len(rows)!=spec['workers'] or len({r['uuid'] for r in rows})!=spec['workers'] or
            any(r['enabled'] is not enabled or r['worker_class']!=spec['worker_class'] for r in rows)):
        raise ValueError('Require effective native/Mirage selector on each actual worker')
    return {r['uuid']:r['hits'] for r in rows}


def generate(args,spec):
    full_contract(spec)
    if os.environ['CUDA_VISIBLE_DEVICES'].split(',')!=spec['serving_gpu_uuids']:raise ValueError('Preserve frozen GPU allocation/order')
    if spec['seeds']!=([42,43] if spec['model']=='qwen' else [42]):raise ValueError('Preserve full original seed policy')
    prerequisite=Path(spec['prerequisite']);receipt=json.loads(prerequisite.read_text())
    if sha(prerequisite)!=spec['prerequisite_sha256'] or not receipt[spec['prerequisite_pass_key']]:raise ValueError('Require completed real-model admission')
    if spec['model']=='qwen':validate_reasoning(spec['qwen'])
    data=datasets(spec);args.output.mkdir(parents=True,exist_ok=False);ipc=args.output/'ipc';ipc.mkdir()
    os.environ.update(TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',ADK_MIRAGE_SPEC='/mirage/spec.json',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    for key in ('VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH','HF_HOME','XDG_CACHE_HOME','TORCH_EXTENSIONS_DIR'):
        os.environ[key]=str(args.output.parent/'cache'/key)
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    config=spec['engine_config']
    if (config['max_model_len']!=32768 or config['dtype']!='bfloat16' or not config['enforce_eager'] or
            config['compilation_config']!=dict(mode=0,cudagraph_mode=0) or config['enable_prefix_caching']):raise ValueError('Preserve frozen eager native-quality contract')
    tokenizer=AutoTokenizer.from_pretrained(config['model'],local_files_only=True)
    if spec['model']=='qwen':
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.reasoning import ReasoningParserManager
        reasoning_class=ReasoningParserManager.get_reasoning_parser('qwen3')
    write(args.output/'provenance.json',dict(spec_sha256=sha(args.spec),config=config,seeds=spec['seeds'],datasets=spec['datasets'],
        shard=args.shard,shards=spec['shards'],scope='Original precision. Natural stopping with frozen quality limits. References/tests never enter prompts. Eager selectors do not establish production timing.'))
    llm=LLM(**config);llm.collective_rpc('mirage_report',args=(str(args.output/'before'),))
    calls=0;total_hits={};expected=0
    with (args.output/'requests.jsonl').open('w') as requests,(args.output/'outputs.jsonl').open('w') as outputs,(args.output/'batches.jsonl').open('w') as batches:
        for kind,items in data.items():
            selected=selection(spec,kind,len(items),args.shard);batch_size=1 if kind=='retrieval' else 6;expected+=len(selected)*len(spec['seeds'])*2
            for start in range(0,len(selected),batch_size):
                batch=selected[start:start+batch_size];questions=[prompt(kind,items[i]) for i in batch]
                inputs=[dict(prompt_token_ids=reasoning_prompt(tokenizer,q)) if spec['model']=='qwen' else chat_prompt(tokenizer,q) for q in questions]
                for seed in spec['seeds']:
                    params=[policy(spec,kind,len(p['prompt_token_ids']),seed) for p in inputs]
                    if any(p['max_tokens']<=0 for p in params):raise ValueError('Prompt exceeds32K quality ceiling')
                    for variant,enabled in (('native',False),('mirage',True)):
                        before=toggle(llm,spec,enabled);metrics_before=[asdict(m) for m in llm.get_metrics()] if spec['model']=='qwen' else None
                        for index,item,p in zip(batch,inputs,params,strict=True):requests.write(json.dumps(dict(dataset=kind,index=index,seed=seed,variant=variant,sampling=p,**item))+'\n')
                        requests.flush();began=time.monotonic();replies=llm.generate(inputs,[SamplingParams(**p) for p in params],use_tqdm=False)
                        if len(replies)!=len(batch):raise ValueError('Missing paired corpus reply')
                        elapsed=time.monotonic()-began;delta=counter_delta(before,toggle(llm,spec,enabled))
                        if not enabled and any(delta.values()):raise ValueError('Native phase executed Mirage')
                        if enabled:
                            for gpu,value in delta.items():total_hits[gpu]=total_hits.get(gpu,0)+value
                        mtp=mtp_delta(metrics_before,[asdict(m) for m in llm.get_metrics()]) if spec['model']=='qwen' else None
                        for index,question,item,p,reply in zip(batch,questions,inputs,params,replies,strict=True):
                            row=serialize(reply)
                            if not row['token_ids'] or row['metrics'] is None or row['metrics']['is_corrupted']:raise ValueError('Require finite complete quality output')
                            if spec['model']=='qwen':
                                raw=tokenizer.decode(row['token_ids'],skip_special_tokens=False);request=ChatCompletionRequest(model='offline-quality',messages=[dict(role='user',content=question)],chat_template_kwargs=CHAT_TEMPLATE_KWARGS)
                                parser=reasoning_class(tokenizer);parser.adjust_initial_state_from_prompt(item['prompt_token_ids']);thought,content=parser.extract_reasoning(raw,request)
                                row.update(raw_text=row['text'],raw_decoded=raw,text=content or '',reasoning_content=thought,thinking_closed=content is not None)
                            row.update(dataset=kind,index=index,seed=seed,variant=variant,sampling=p)
                            outputs.write(json.dumps(row)+'\n');calls+=1
                        outputs.flush();batches.write(json.dumps(dict(dataset=kind,indices=batch,seed=seed,variant=variant,wall_seconds=elapsed,device_counter_delta=delta,mtp=mtp))+'\n');batches.flush()
                print(json.dumps(dict(dataset=kind,completed=start+len(batch),selected=len(selected),calls=calls)),flush=True)
    if calls!=expected or not any(total_hits.values()) or spec['model']=='qwen' and any(v<=0 for v in total_hits.values()):raise ValueError('Incomplete functional coverage or inactive candidate')
    llm.collective_rpc('mirage_report',args=(str(args.output/'actual_inputs'),'1',','.join(g for g,v in total_hits.items() if v>0)))
    write(args.output/'completion.json',dict(completed=True,promoted=False,calls=calls,spec_sha256=sha(args.spec),shard=args.shard,device_counter_delta=total_hits))


def grade(args,spec):
    full_contract(spec)
    data=datasets(spec);records={};requests={};shards=set()
    for directory in map(Path,spec['generation_outputs']):
        receipt=json.loads((directory/'completion.json').read_text());provenance=json.loads((directory/'provenance.json').read_text())
        if not receipt['completed'] or receipt['spec_sha256']!=sha(args.spec) or provenance['config']!=spec['engine_config'] or receipt['shard'] in shards:raise ValueError('Incomplete, duplicate or unmatched shard')
        shards.add(receipt['shard'])
        for filename,target in [('requests.jsonl',requests),('outputs.jsonl',records)]:
            for line in (directory/filename).open():
                row=json.loads(line);key=(row['variant'],row['seed'],row['dataset'],row['index'])
                if key in target:raise ValueError('Duplicate functional record')
                target[key]=row
    expected={(v,s,k,i) for v in ('native','mirage') for s in spec['seeds'] for k,items in data.items() for i in indices(spec,k,len(items))}
    if shards!=set(range(spec['shards'])) or records.keys()!=expected or requests.keys()!=expected:raise ValueError('Require complete frozen corpus/seed/pair coverage')
    for v,s,k,i in expected:
        r=requests[v,s,k,i]
        if r['sampling']!=policy(spec,k,len(r['prompt_token_ids']),s) or r['prompt_token_ids']!=requests['native',s,k,i]['prompt_token_ids']:raise ValueError('Unmatched paired prompt/policy')
    args.output.mkdir(parents=True,exist_ok=False);scores={};memo={}
    with (args.output/'outcomes.jsonl').open('w') as out:
        for key,row in sorted(records.items()):
            v,s,k,i=key;task=data[k][i]
            if k=='humaneval':
                code=code_answer(row['text'],task);identity=(i,code)
                if identity not in memo:memo[identity]=sandbox(code,task,spec['docker_image'])
                passed=memo[identity]
            else:
                answer=numeric_answer(row['text']);passed=answer is not None and answer==numeric_answer(task['answer'])
            scores[key]=bool(passed);out.write(json.dumps(dict(variant=v,seed=s,dataset=k,index=i,passed=bool(passed),finish_reason=row['finish_reason']))+'\n');out.flush()
    losses=[(s,k,i) for v,s,k,i in expected if v=='native' and scores['native',s,k,i] and not scores['mirage',s,k,i]]
    write(args.output/'summary.json',dict(paired_no_regression_on_this_corpus=not losses,native_correct_candidate_incorrect=sorted(losses),promoted=False,
        counts={k:len(indices(spec,k,len(items))) for k,items in data.items()},
        scores={str(s):{v:{k:sum(ok for (variant,seed,kind,i),ok in scores.items() if (variant,seed,kind)==(v,s,k)) for k in data} for v in ('native','mirage')} for s in spec['seeds']},
        scope='Full declared frozen cohort and seeds; zero native-correct losses required. No universal quality or production speed guarantee.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('generate','grade'))
    parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--shard',type=int,default=0)
    args=parser.parse_args();{'generate':generate,'grade':grade}[args.action](args,json.loads(args.spec.read_text()))

"""Snapshot the reproducing E2B MP0 control after its known case85 response."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid

import inference_e2b_offline_batch_control as original
from inference_bench import serialize,sha,write


def worker(args,data):
    original.validate_inputs(data)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=original.UUID:raise ValueError('Require the original physical GPU1')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(p.name!='cache' for p in args.output.iterdir()):raise ValueError('Never reuse previous model records')
    ipc=args.output/'ipc';ipc.mkdir()
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),
        VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        ADK_NATIVE_IDENTITY_DIR=str(args.output/'identity'),ADK_NATIVE_STATE_DIR=str(args.output/'state'))
    for key in ['VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH']:
        os.environ[key]=str(args.output/'cache'/key)
    from vllm import LLM,SamplingParams
    config=copy.deepcopy(data['config']);config['worker_extension_cls']='native_extension.FullStepExport'
    config['worker_cls']='native_worker.NativeBoundaryWorker'
    llm=LLM(**config);target=None;calls=0;count=0
    with (args.output/'requests.jsonl').open('w') as requests,(args.output/'outputs.jsonl').open('w') as outputs:
        for group in [data['requests']]+[[r] for r in data['requests'][:3]]:
            calls+=1
            if calls==4:llm.collective_rpc('boundary_arm')
            phase='batch_before' if calls==1 else 'serial_first';prompts=[dict(prompt_token_ids=r['prompt_token_ids']) for r in group]
            requests.write(json.dumps(dict(call=calls,phase=phase,indices=[r['index'] for r in group],prompts=prompts,
                sampling=dict(temperature=0.,max_tokens=512,seed=None,logprobs=None)))+'\n');requests.flush()
            replies=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=512),use_tqdm=False)
            if len(replies)!=len(group):raise ValueError('Missing native control reply')
            for request,reply in zip(group,replies,strict=True):
                row=serialize(reply)
                row['stop_reason']=reply.outputs[0].stop_reason
                if (list(reply.prompt_token_ids)!=request['prompt_token_ids'] or not row['token_ids'] or len(row['token_ids'])>512 or
                        row['finish_reason'] not in ('stop','length') or row['metrics'] is None or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']):
                    raise ValueError('Changed actual native prompt work, output or preemption')
                outputs.write(json.dumps(dict(call=calls,phase=phase,dataset=request['dataset'],index=request['index'],
                    actual_prompt_token_ids=list(reply.prompt_token_ids),**row))+'\n');outputs.flush();count+=1
                if calls==4:
                    if request['index']!=85:raise ValueError('Preserve the original first nine control responses')
                    target=request['prompt_token_ids'],row['token_ids']
    if count!=9 or target is None:raise ValueError('Incomplete original nine-response prefix')
    capture=export_capture(llm,args.output,args.reference,dict(row,actual_prompt_token_ids=list(reply.prompt_token_ids)))
    reports=llm.collective_rpc('e2b_native_state',args=(original.UUID,*target))
    if len(reports)!=1 or reports[0]['uuid']!=original.UUID or reports[0]['skipped']:
        raise ValueError('Require actual loaded-state capture on original GPU1')
    write(args.output/'native_completion.json',dict(completed=True,promoted=False,model_responses=count,full_quality_qualified=False,
        worker_state=reports[0],config=config,native_capture=capture,scope='Original B6 plus three B1 calls and unchanged native sampling/math. Native335 required before previous334/445 snapshot export; separate current335/446 observation retained. Read-only state RPC follows. No Mirage/model/full-quality/speed claim.'))
    controls=[json.loads(line) for line in (args.output/'outputs.jsonl').read_text().splitlines()]
    expected=[json.loads(line) for line in Path(args.spec['control_outputs']).read_text().splitlines()]
    write(args.output/'native_control_comparison.json',validate_controls(controls,expected))
    actual_state=json.loads((args.output/'state/state.json').read_text())
    original_state=json.loads(Path(args.spec['raw_state']).read_text())
    keys=('kind','name','dtype','shape','stride','bytes','sha256')
    records=lambda state:{r['name']:{key:r[key] for key in keys} for r in state['tensors']}
    if len(actual_state['tensors'])!=621 or records(actual_state)!=records(original_state):
        raise ValueError('Original621 loaded model tensors differ')
    from integration import run
    run(llm,args,data,row)


def validate_controls(controls,expected):
    if len(controls)!=9 or len(expected)!=9:
        raise ValueError('Original nine-request warming history required')
    comparisons=[]
    for actual,reference in zip(controls,expected,strict=True):
        for key in ('call','dataset','index','actual_prompt_token_ids'):
            if actual[key]!=reference[key]:raise ValueError('Native control request differs: '+key)
        changed=[key for key in ('token_ids','text','finish_reason','stop_reason') if actual[key]!=reference[key]]
        if actual['call']>1 and changed:
            raise ValueError('Original serial control differs: '+','.join(changed))
        comparisons.append(dict(call=actual['call'],index=actual['index'],changed_output_fields=changed))
    return dict(serial_controls_exact=True,all_nine_exact=all(not row['changed_output_fields'] for row in comparisons),
        responses=comparisons,policy='Exact current B1 target/warm controls plus model-state binding; B6 output differences diagnostic only',
        full_quality_qualified=False,speed_qualified=False)



def export_capture(llm,output,reference,target):
    from gates import compare_native_target
    compare_native_target(target,json.loads(Path(reference).read_text()))
    position=len(target['actual_prompt_token_ids'])+len(target['token_ids'])-2
    captures=llm.collective_rpc('boundary_take',args=(position,334))
    if len(captures)!=1 or len(captures[0][0])!=6:
        raise ValueError('Six actual materialized native boundaries required')
    values,bindings=captures[0]
    import torch
    torch.save(values,output/'materialized_BF16.pt')
    write(output/'bindings.json',bindings)
    return dict(native335_exact=True,replay_count=334,actual_position=position,materialized_boundaries=6,Mirage_executed=False)

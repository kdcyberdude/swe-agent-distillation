"""Create-only diagnostic prompts, retained-SFT adapter export and queue recipe.

CPU tokenizer/100 adapter tensors only; never load base model or start a server.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def write(path,value):
    if path.exists():
        assert json.loads(path.read_text())==value,'Retained preparation artifact differs: '+str(path)
        return
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def prepare():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and set(os.sched_getaffinity(0))=={28,29}
    torch.set_num_threads(2)
    serving=module(HERE/'e2b_serving_entry_v1.py','_density_serving_prepare')
    cycle=module(HERE/'e2b-grpo-full-cycle-entry-v2.py','_density_export_prepare')
    actor=serving.prepare(0,18080)
    base=serving.BASE;tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    tool={'type':'function','function':{'name':'bash','description':'Run a shell command in an isolated example environment.',
        'parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}
    cases=[]
    for name,index,messages in [
        ('ordinary_tool',0,[{'role':'system','content':'You are a coding assistant. Use tools to inspect files before editing.'},
            {'role':'user','content':'In this illustrative environment, inspect the files needed to fix a missing final newline.'}]),
        ('summary_conditioned_tool',1,[{'role':'system','content':'You are a coding assistant. A frozen summary replaces earlier context; it is not a new action.'},
            {'role':'user','content':'Frozen summary: a previous inspection found one Python file lacking a final newline. No files have been changed. Continue by inspecting the relevant file with a tool.'}])]:
        ids=tokenizer.apply_chat_template(messages,tools=[tool],tokenize=True,add_generation_prompt=True,enable_thinking=True)
        if hasattr(ids,'input_ids'):ids=ids.input_ids
        if ids and isinstance(ids[0],list):ids=ids[0]
        assert all(type(t) is int and t>=0 for t in ids) and 0<len(ids)<32735
        cases.append({'name':name,'seed':7+index,'resum_segment_index':index,'messages':messages,'tools':[tool],
            'input_ids':ids,'prompt_action_mask':[False]*len(ids),'rendered_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()})
    inputs=HERE/'e2b_actor_density_v1_inputs.json'
    write(inputs,{'kind':'e2b_density_harmless_rendered_fixture_v1','cases':cases,'synthetic_prompt_fixture':True,
        'contains_dataset_tasks':False,'actual_compactor_generation_claimed':False,'source_sha256':actor['source_sha256'],
        'scope':'Ordinary and summary-conditioned prompt geometry only; no rollout, task reward or heldout exposure'})
    source=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_quality_pointer_v1_r6/worker/adapters.full.safetensors'
    weights=load_file(source,device='cpu');weights={key.removeprefix('module.'):value for key,value in weights.items()}
    class AdapterOnly:
        def named_parameters(self):return ((name,torch.nn.Parameter(value,requires_grad=True)) for name,value in weights.items())
    directory=HERE/'e2b_actor_density_v1_adapter'
    identity={'source':'retained_E2B_SFT_6update','source_full_adapters':str(source),
        'source_full_adapters_sha256':sha(source),'density_diagnostic_only':True}
    if directory.exists():
        exported=json.loads((directory/'adapter_manifest.json').read_text())
        assert exported['identity']==identity and sha(directory/'adapter_model.safetensors')==exported['safetensors_file_sha256']
        actual=load_file(directory/'adapter_model.safetensors',device='cpu')
        objective=cycle.native().objective
        expected={objective.peft_key(name):tensor for name,tensor in weights.items()}
        assert set(actual)==set(expected) and all(torch.equal(actual[key].view(torch.uint8),expected[key].view(torch.uint8)) for key in actual)
    else:exported=cycle.export_actor_adapter(AdapterOnly(),directory,identity=identity)
    assert exported['nonzero_B_elements']>0 and exported['tensor_count']==100
    adapter={'alias':'e2b-density-sft-nonzero-v1','directory':str(directory),'source_full_adapters':str(source),
        'source_full_adapters_sha256':sha(source),'export':exported,'resident_bytes_verified':False}
    packages=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    paths=[Path(p) for p in actor['source_sha256']]
    paths += [HERE/name for name in ['e2b_actor_density_v1.py','e2b_grpo_native_v1.py','e2b_serving_entry_v1.py','e2b-grpo-full-cycle-entry-v2.py','prepare_e2b_actor_density_v1.py']]
    paths += [ROOT/name for name in ['benchmarks/training_perf/gpu_queue.py','benchmarks/gpu_setup/run.py','benchmarks/resum_training.py',
        'grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py','models/gemma-4-E2B-it/generation_config.json']]
    paths += [packages/name for name in ['vllm/entrypoints/openai/completion/protocol.py','vllm/entrypoints/openai/completion/serving.py',
        'vllm/lora/lora_model.py','vllm/lora/utils.py','transformers/models/gemma4/modeling_gemma4.py']]
    paths += [inputs,source,*directory.iterdir()]
    pins={str(p):sha(p) for p in paths}
    packet=HERE/'e2b_actor_density_v1_packet.json'
    write(packet,{'kind':'e2b_actual_actor_native_density_packet_v1','actor':actor,'adapter':adapter,'inputs':str(inputs),
        'gpus':[0,2],'server_cores':list(range(8)),'learner_cores':list(range(8,12)),
        'thresholds':{'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10},'source_sha256':pins,
        'scope':'Sampled HTTP raw generated/independent native prompt/nativeTorch density only; no effective sampler tap, resident-byte or GRPO quality witness'})
    pins[str(packet)]=sha(packet)
    manifest=HERE/'e2b_actor_density_v1_manifest.json'
    job={'label':'e2b_actual_actor_native_density_v1','kind':'diagnostic','gpus':[0,2],'cpu_threads':12,'worker_threads':4,
        'timeout_seconds':600,'max_ram_gib':48,'max_gpu_memory_mib':{'0':30000,'2':22528},
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_actor_density_v1.py'),'--packet',str(packet),'--output','{output}'],
        'source_sha256':pins,'decision':'Base and source-bound nonzero E2B adapter HTTP selected-action density versus same represented BF16 native learner; reject first wrong mask/mean>.02/max>.10. No training or rollout/quality admission.'}
    queue=module(ROOT/'benchmarks/training_perf/gpu_queue.py','_density_queue_validate');queue.validate(job)
    write(manifest,job)
    report={'kind':'e2b_actor_density_cpu_preparation_v1','model_weights_loaded':False,'CUDA_context_created':torch.cuda.is_initialized(),
        'cases':[{'name':c['name'],'prompt_tokens':len(c['input_ids']),'rendered_ids_sha256':c['rendered_ids_sha256']} for c in cases],
        'adapter':exported,'packet_sha256':sha(packet),'manifest_sha256':sha(manifest),'queue_valid':True,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'runtime_density_unmeasured':True}
    write(HERE/'e2b_actor_density_v1_preparation.json',report)
    print(json.dumps(report))


if __name__=='__main__':prepare()

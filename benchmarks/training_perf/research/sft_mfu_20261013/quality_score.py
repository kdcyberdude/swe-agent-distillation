"""Queue-owned single-GPU common-native scoring of sealed external SFT holdout."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HOLDOUT = HERE.parent/'sft-quality-preparation-v1/sft_quality_holdout44_v1.json'
HOLDOUT_SHA = '0a1e3ca8ed0cf056c3a24fa1baeef7e36025ffb4c15977f548f969da6a47cd49'
SCORER = HERE.parent/'sft_quality_nll_v1.py'
SCORER_SHA = '297ce7431b6cb71df42a0423b04ea4e7ee1d6d89f5d338a7c10c74bfbba37e0b'
INITIAL_ADAPTER_SHA = '80f3fcfe0e7112f4b7562867410ffd6219eac5aee24baeb920ecbb431b710fd2'
BASE = ROOT/'models/gemma-4-E2B-it'
CONFIG_SHA = '1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330'


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def endpoint(argument):
    label,separator,path=argument.partition('=')
    require(separator and label and label!='initial','Use --state LABEL=rankN.training-state.safetensors')
    state=Path(path).resolve()
    require(state.name.endswith('.training-state.safetensors') and state.stat().st_size<50*2**20,
            'Bounded rank-local adapter/Adam state required')
    metadata_path=state.with_suffix('.json')
    metadata=json.loads(metadata_path.read_text())
    require(metadata['format']=='sft_local_adapter_adam_state_v1' and len(metadata['parameter_names'])==100
            and len(metadata['tensors'])==400 and metadata['world_size']==6
            and all('lora_' in name for name in metadata['parameter_names'])
            and not any(row['distributed'] for row in metadata['tensors'].values()),
            'Expected all100 replicated E2B q/v adapter tensors')
    return label,state,metadata_path,metadata


def preparation(arguments):
    require(sha(HOLDOUT)==HOLDOUT_SHA and sha(SCORER)==SCORER_SHA and sha(BASE/'config.json')==CONFIG_SHA,
            'Heldout/scorer/model config pin changed')
    fixture=json.loads(HOLDOUT.read_text())
    require(fixture['format']=='sft_quality_eval_v1' and fixture['role']=='evaluation_only'
            and len(fixture['examples'])==44 and all(0<len(row['input_ids'])<=3102 for row in fixture['examples']),
            'Only sealed short external heldout rows may be scored')
    training=json.loads((HERE.parent/'e2b-sft-32k-context-resume-20261011-long-e2b-v1.json').read_text())
    for key in ('repo','instance_id'):
        require(not ({row['source'][key] for row in fixture['examples']} &
                     {row['source'][key] for row in training['examples']}),'External train/heldout overlap')
    endpoints=[endpoint(argument) for argument in arguments]
    require(len(endpoints)<=2 and len({item[0] for item in endpoints})==len(endpoints),
            'At most two uniquely named final endpoints plus one common initial score')
    return fixture,endpoints


def adapter_digest(torch,parameters):
    digest=hashlib.sha256()
    for parameter in parameters:
        digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def restore_adapters(torch,policy,state,metadata):
    from safetensors import safe_open
    parameters={name:parameter for name,parameter in policy.named_parameters() if parameter.requires_grad}
    names=[name.removeprefix('module.') for name in metadata['parameter_names']]
    require(list(parameters)==names,'Exact original ordered q/v LoRA parameter names required')
    steps=set()
    with safe_open(str(state),framework='pt',device='cpu') as file,torch.no_grad():
        require(set(file.keys())==set(metadata['tensors']),'State payload keys differ from metadata')
        for index,name in enumerate(names):
            value=file.get_tensor(f'parameter_{index}');parameter=parameters[name]
            require(value.shape==parameter.shape and value.dtype==parameter.dtype and bool(torch.isfinite(value).all()),
                    'Finite represented adapter shape/dtype mismatch')
            parameter.copy_(value.to(parameter.device))
            step=file.get_tensor(f'optimizer_{index}_step')
            require(step.numel()==1 and bool(torch.isfinite(step).all()),'Finite scalar Adam step required')
            steps.add(float(step))
    require(len(steps)==1 and next(iter(steps))>=1 and next(iter(steps)).is_integer(),
            'Consistent positive integer optimizer steps required')
    return int(next(iter(steps)))


def run(arguments,output):
    signal.alarm(180)
    began=time.monotonic();fixture,endpoints=preparation(arguments)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    require(len(visible)==1 and visible[0].startswith('GPU-'),'Queue must assign one explicit GPU UUID')
    import torch
    from transformers import Gemma4ForConditionalGeneration
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(7)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(18*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    require('sdpa' not in gemma.ALL_ATTENTION_FUNCTIONS._local_mapping
            and gemma.ALL_ATTENTION_FUNCTIONS['sdpa'].__module__=='transformers.integrations.sdpa_attention',
            'Common scorer requires the original native SDPA implementation')
    model=Gemma4ForConditionalGeneration.from_pretrained(BASE,dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True)
    text,head,config=model.model.language_model,model.lm_head,model.config.text_config
    class LoRA(torch.nn.Module):
        def __init__(self,linear):
            super().__init__();self.base_layer=linear
            self.lora_A=torch.nn.Linear(linear.in_features,32,bias=False,dtype=torch.bfloat16)
            self.lora_B=torch.nn.Linear(32,linear.out_features,bias=False,dtype=torch.bfloat16)
            torch.nn.init.kaiming_uniform_(self.lora_A.weight,a=5**.5)
            torch.nn.init.zeros_(self.lora_B.weight)
        def forward(self,inputs):
            return self.base_layer(inputs)+self.lora_B(self.lora_A(inputs))*2
    model.requires_grad_(False)
    for layer in text.layers:
        for name in ('q_proj','v_proj'):
            projection=getattr(layer.self_attn,name,None)
            if isinstance(projection,torch.nn.Linear):setattr(layer.self_attn,name,LoRA(projection))
    class TextPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.text_model,self.lm_head=text,head;self.config=config
        def forward(self,ids):
            return self.text_model(input_ids=ids,use_cache=False).last_hidden_state
    policy=TextPolicy().to('cuda').train();del model
    parameters=[parameter for parameter in policy.parameters() if parameter.requires_grad]
    require(len(parameters)==100 and adapter_digest(torch,parameters)==INITIAL_ADAPTER_SHA,
            'Fresh initial LoRA weights differ from the original training checkpoint')
    scorer=load(SCORER,'common_native_sft_quality')
    scorer.validate_fixture(fixture)
    scores={};output.mkdir(parents=True,exist_ok=True)
    def evaluate(label,provenance):
        torch.cuda.synchronize();start=time.monotonic()
        records=scorer.score_local(policy,fixture,hidden=lambda ids:policy(ids.unsqueeze(0)).squeeze(0),
            head=head,config=config,device='cuda',native_context=nullcontext,
            accelerator_rng_context=lambda:torch.random.fork_rng(devices=[0]))
        torch.cuda.synchronize()
        scores[label]={'score':scorer.aggregate_nll(records,fixture),'records':records,'seconds':time.monotonic()-start,
            'adapter_sha256':adapter_digest(torch,parameters),'provenance':provenance}
        print(json.dumps({'event':'quality','label':label,'nll':scores[label]['score']['nll'],'seconds':scores[label]['seconds']}),flush=True)
    evaluate('initial',{'seed':7,'optimizer_step':0})
    for label,state,metadata_path,metadata in endpoints:
        state_sha=sha(state);step=restore_adapters(torch,policy,state,metadata)
        evaluate(label,{'state':str(state),'state_sha256':state_sha,'metadata_sha256':sha(metadata_path),'optimizer_step':step})
        require(sha(state)==state_sha,'Training state changed during scoring')
    paired=None
    if len(endpoints)==2:
        require(scores[endpoints[0][0]]['provenance']['optimizer_step']==scores[endpoints[1][0]]['provenance']['optimizer_step'],
                'Paired quality endpoints must represent the same optimizer update')
        statistics=load(HERE.parent/'analyze_sft_quality_pair_v1.py','sft_quality_statistics')
        native,candidate=(scores[item[0]]['score'] for item in endpoints)
        paired=statistics.bootstrap(native['per_repo'],candidate['per_repo'])
        paired.update(native_label=endpoints[0][0],candidate_label=endpoints[1][0],
            observed_NLL_delta=candidate['nll']-native['nll'],margin_nats_per_token=.01,
            pilot_noninferiority_pass=paired['upper95_nats_per_token']<=.01)
    result={'schema':'sft_mfu_20261013_common_native_quality_v1','scores':scores,'paired_repository_uncertainty':paired,
        'fixture':str(HOLDOUT),'fixture_sha256':HOLDOUT_SHA,'scorer_sha256':SCORER_SHA,'source_sha256':sha(__file__),
        'GPU_UUID':visible[0],'torch':torch.__version__,'attention':'original HF SDPA for every endpoint',
        'seconds':time.monotonic()-began,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'quality_scope':'External heldout teacher-forced NLL pilot; no repair/convergence or equivalent-quality time/energy claim.',
        'training_timing_includes_this_evaluation':False,'protected129task_evaluation_used':False}
    payload=json.dumps(result,indent=2,allow_nan=False)+'\n'
    require(len(payload.encode())<5*2**20,'Bounded5MiB evaluation output')
    with (output/'quality.json').open('x') as file:file.write(payload)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--state',action='append',default=[])
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:
        if args.output is None:parser.error('--run requires --output')
        run(args.state,args.output)
    else:
        fixture,endpoints=preparation(args.state)
        print(json.dumps({'GPU_calls':0,'model_payload_reads':0,'fixture_sha256':HOLDOUT_SHA,
            'examples':len(fixture['examples']),'endpoints':[item[0] for item in endpoints],
            'limits':{'CPU_threads':2,'host_RAM_GiB':16,'GPU_GiB':18,'seconds':180,'output_MiB':5}}))

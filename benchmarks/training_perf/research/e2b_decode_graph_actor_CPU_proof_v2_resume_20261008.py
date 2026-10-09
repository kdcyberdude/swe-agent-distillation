"""Stdlib source inversion and passive replay/RNG stand-ins; no real framework."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace as S,ModuleType
import e2b_decode_graph_actor_worker_v2_resume_20261008 as worker
import e2b_cycle_runtime_witness_v1 as head

HERE=worker.HERE
RUNTIME=HERE/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'

class Processor:
    head_dtype='torch.float32';soft_cap=30.;scale=1.;logits_as_input=False

class State:
    device='cpu';dtype='torch.uint8'
    def __init__(self,value):self.value=value
    def numel(self):return 8
    def numpy(self):return bytearray(self.value.to_bytes(8,'little'))

class Generator:
    value=0
    def initial_seed(self):return 731731
    def get_state(self):return State(self.value)

class Tensor:
    def __init__(self,address):self.address=address
    def data_ptr(self):return self.address

class Graph:
    def __init__(self):self.calls=0
    def replay(self):self.calls+=1;return 'native-replay-return'

class Base:
    def e2b_begin_distribution_witness(self,*args):
        self.native=self.model_runner.sampler.forward
        def observed(logits,sampling_metadata,predict_bonus_token=False,logprobs_mode_override=None):
            return self.native(logits,sampling_metadata,predict_bonus_token,logprobs_mode_override)
        self.model_runner.sampler.forward=observed
        return {'armed':True,'worker_pid':os.getpid(),'observer_arm':'original'}
    def e2b_take_distribution_witness(self,request):
        self.model_runner.sampler.forward=self.native
        return {'all_sampled_calls_recorded':3,'internal_engine_request_id':'req'}


def main():
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:raise AssertionError(name)
    runtime_v1=HERE/'e2b_decode_graph_actor_runtime_resume_20261008.py'
    before="        def sampler_forward(logits,metadata,*a,**kw):\n            before=rng_states(metadata);output=observed_sampler(logits,metadata,*a,**kw);after=rng_states(metadata)"
    after="        def sampler_forward(*a,**kw):\n            metadata=inspect.signature(observed_sampler).bind(*a,**kw).arguments['sampling_metadata']\n            before=rng_states(metadata);output=observed_sampler(*a,**kw);after=rng_states(metadata)"
    check('runtime_v2_only_one_calling_convention_seam',runtime_v1.read_text().count(before)==1 and runtime_v1.read_text().replace(before,after,1)==RUNTIME.read_text())
    runner_source=HERE.parents[2]/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
    runner_tree=ast.parse(runner_source.read_text())
    nativecalls=[n for n in ast.walk(runner_tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and ast.unparse(n.func)=='self.sampler']
    check('installed_native_sampler_keywords_source_bound',any([k.arg for k in call.keywords]==['logits','sampling_metadata'] for call in nativecalls))
    observed_tree=ast.parse((HERE/'e2b_chat_sampler_witness_v1.py').read_text())
    declared=[n for n in ast.walk(observed_tree) if isinstance(n,ast.FunctionDef) and n.name=='sampler_forward']
    check('original_observer_sampling_metadata_signature',len(declared)==1 and [a.arg for a in declared[0].args.args]==['logits','sampling_metadata','predict_bonus_token','logprobs_mode_override'])
    code,seams=worker.fork_source();inverse=code
    for before,after in reversed(seams):
        check('unique_inverse_'+str(len(checks)),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
    original=Path(worker.original.__file__).read_text()
    check('inverse_exact_source_and_AST',inverse==original and ast.dump(ast.parse(inverse))==ast.dump(ast.parse(original)))
    check('finite_declared_source_fork',len(seams)==19 and worker.BUDGET['CPU_threads']==3)
    packet=worker.read(HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json')
    eager=worker.actor_command(packet,'eager');graph=worker.actor_command(packet,'graph')
    old=worker.original.actor_command(packet);old[old.index('--worker-extension-cls')+1]=worker.EXTENSION
    check('eager_argv_only_declared_extension',eager==old)
    expected=eager.copy();expected.remove('--enforce-eager');expected+=['--compilation-config',json.dumps(worker.GRAPH_CONFIG,separators=(',',':'))]
    check('graph_exact_one_flag_and_config_change',graph==expected)
    rejects('undeclared_arm_rejected',lambda:worker.actor_command(packet,'other'))
    default=subprocess.run([sys.executable,'-B',worker.__file__],capture_output=True,text=True,check=True)
    check('worker_default_off',json.loads(default.stdout)=={'dispatch_admitted':False,'GPU_calls':0,'HTTP_calls':0,'framework_imports':0})
    tree=ast.parse(RUNTIME.read_text());nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    context=S(value=None)
    def get_context():return context.value
    class Wrapper:
        def __init__(self):self.runtime_mode=S(name='FULL');self.concrete_cudagraph_entries={};self.eager=0
        def __call__(self,*a,**kw):
            if get_context().cudagraph_runtime_mode.name=='NONE':self.eager+=1;return 'native-eager-return'
            entry=self.concrete_cudagraph_entries[get_context().batch_descriptor]
            entry.cudagraph.replay();return entry.output
    class Descriptor:
        num_tokens=1;num_reqs=1;uniform=True;has_lora=True;num_active_loras=2
    class Runner:
        def profile_cudagraph_memory(self):self.profile_calls+=1;return 128
        def capture_model(self):self.capture_calls+=1;return 256
    modules={name:ModuleType(name) for name in ('torch','vllm','vllm.compilation','vllm.compilation.cuda_graph','vllm.forward_context')}
    modules['torch'].Tensor=Tensor;modules['torch'].cuda=S(CUDAGraph=Graph)
    modules['vllm.compilation.cuda_graph'].CUDAGraphWrapper=Wrapper
    modules['vllm.forward_context'].get_forward_context=get_context
    modules['vllm.forward_context'].is_forward_context_available=lambda:context.value is not None
    saved={name:sys.modules.get(name) for name in modules};sys.modules.update(modules)
    oldenv={name:os.environ.get(name) for name in ('VLLM_USE_BREAKABLE_CUDAGRAPH','VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS')}
    os.environ['VLLM_USE_BREAKABLE_CUDAGRAPH']='0';os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS']='1'
    try:
        for arm in ('eager','graph'):
            ns={'__file__':str(RUNTIME),'ast':ast,'hashlib':hashlib,'inspect':inspect,'os':os,'Path':Path,'textwrap':textwrap,'time':time,
                'head':head,'require':worker.require,'ObserverScreenWitness':Base,'ARM':arm,'STARTUP':[],'STARTUP_ORIGINALS':{}}
            exec(compile(ast.Module(body=nodes,type_ignores=[]),str(RUNTIME),'exec'),ns)
            ns['observe_startup'](Runner)
            runner=Runner();runner.profile_calls=runner.capture_calls=0
            if arm=='graph':check('startup_original_returns_'+arm,runner.profile_cudagraph_memory()==128 and runner.capture_model()==256)
            runner.use_async_scheduling=False;runner.kv_cache_config=S(num_blocks=20,kv_cache_groups=[S(kv_cache_spec=S(block_size=16))])
            runner.model=S(language_model=S(logits_processor=Processor(),config=S(head_dtype='float32'),lm_head=S(weight=S(dtype='torch.bfloat16',shape=(262144,1536)))))
            wrapper=Wrapper();desc=Descriptor();nativegraph=Graph();wrapper.concrete_cudagraph_entries[desc]=S(cudagraph=nativegraph,output='original-output')
            runner.requests={'req':S(prompt_token_ids=[1,2,3])}
            runner.input_batch=S(req_ids=['req'],num_reqs=1,request_lora_mapping=[1],lora_id_to_lora_request={1:object()},num_computed_tokens_cpu=[0])
            def model_forward(**kw):return wrapper(**kw) if arm=='graph' else 'native-eager-return'
            runner._model_forward=model_forward;gen=Generator();native_calls=[]
            def sample(logits,sampling_metadata,predict_bonus_token=False,logprobs_mode_override=None):
                native_calls.append((logits,predict_bonus_token,logprobs_mode_override));sampling_metadata.generators[0].value+=1;return 'original-sample'
            runner.sampler=S(forward=sample)
            config=S(mode=0,cudagraph_mode=S(name='FULL_DECODE_ONLY' if arm=='graph' else 'NONE'),cudagraph_capture_sizes=[1],max_cudagraph_capture_size=1,cudagraph_specialize_lora=True,cudagraph_num_of_warmups=1)
            obj=ns['GraphActorWitness']();obj.model_runner=runner;obj.cudagraph_memory_estimate=128 if arm=='graph' else 0
            obj.vllm_config=S(model_config=S(model=str(worker.ROOT/'models/gemma-4-E2B-it'),enforce_eager=arm=='eager',max_model_len=32768,hf_config=S(head_dtype='float32',text_config=S(head_dtype='float32'))),
                parallel_config=S(tensor_parallel_size=1),use_v2_model_runner=False,compilation_config=config,lora_config=S(max_loras=1,specialize_active_lora=False))
            fields=obj.e2b_decode_graph_head();worker.check_head(fields,arm)
            check('actual_head_and_startup_return_contract_'+arm,fields['enforce_eager'] is (arm=='eager') and fields['decode_graph']['startup_observer_restored'])
            bad=copy.deepcopy(fields);bad['enforce_eager']=arm!='eager';rejects('wrong_eager_execution_flag_'+arm,lambda:worker.check_head(bad,arm))
            bad=copy.deepcopy(fields);bad['realized_soft_cap']=0;rejects('native_head_math_preserved_'+arm,lambda:worker.check_head(bad,arm))
            obj.e2b_begin_distribution_witness('req','prompt','alias','adapter',512,'original')
            for index in range(3):
                runner.input_batch.num_computed_tokens_cpu[0]=0 if index==0 else 3+index
                context.value=S(cudagraph_runtime_mode=S(name='FULL' if arm=='graph' and index>0 else 'NONE'),batch_descriptor=desc)
                result=runner._model_forward(input_ids=Tensor(101),positions=Tensor(202))
                check('native_model_return_'+arm+str(index),result==('original-output' if arm=='graph' and index>0 else 'native-eager-return'))
                metadata=S(generators={0:gen})
                if index==1:sampled=runner.sampler.forward(logits='logits',sampling_metadata=metadata)
                elif index==2:sampled=runner.sampler.forward('logits',metadata,False,None)
                else:sampled=runner.sampler.forward('logits',metadata)
                check('native_sampler_return_'+arm+str(index),sampled=='original-sample')
            witness=obj.e2b_take_distribution_witness('req');out=worker.check_observation(witness,arm)
            check('passive_once_return_RNG_and_restoration_'+arm,len(native_calls)==3 and gen.value==3 and out['actual_replays']==(2 if arm=='graph' else 0)
                and runner._model_forward is model_forward and runner.sampler.forward is sample and not hasattr(obj,'_decode_graph_state'))
            check('keyword_positional_optional_arguments_unchanged_'+arm,native_calls==[('logits',False,None)]*3)
            for name,mutate in [('restoration',lambda o:o.update(replay_restored=False)),('seed',lambda o:o['RNG'][0]['before'][0].update(initial_seed=1)),
                ('lora',lambda o:o['forwards'][1].update(lora_id=0)),('coverage',lambda o:o['RNG'].pop()),
                ('prefill',lambda o:o['forwards'][0].update(runtime_mode='FULL'))]:
                bad=copy.deepcopy(witness);mutate(bad['decode_graph_observation']);rejects(name+'_rejected_'+arm,lambda bad=bad:worker.check_observation(bad,arm))
            if arm=='graph':
                for name,mutate in [('replay',lambda o:o['wrappers'][1].update(actual_replay_calls=0)),
                    ('wrong_key',lambda o:o['forwards'][1]['descriptor'].update(num_active_loras=1)),
                    ('address',lambda o:o['wrappers'][2]['input_tensor_addresses'].update(input_ids=999)),
                    ('configured_only',lambda o:o['wrappers'][1].update(entry_graph_existed=False))]:
                    bad=copy.deepcopy(witness);mutate(bad['decode_graph_observation']);rejects(name+'_rejected',lambda bad=bad:worker.check_observation(bad,arm))
                check('startup_observation_exact_once',runner.profile_calls==runner.capture_calls==1)
    finally:
        for name,value in saved.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
        for name,value in oldenv.items():
            if value is None:os.environ.pop(name,None)
            else:os.environ[name]=value
    check('no_real_framework_imports',not any(n in sys.modules for n in ('torch','vllm','numpy','triton')))
    result={'schema':'e2b_decode_graph_actor_CPU_proof_v2','status':'PASS','check_count':len(checks),'checks':checks,
        'source_sha256':{str(p):worker.sha(p) for p in (Path(worker.__file__),RUNTIME,Path(__file__).resolve())},
        'source_fork_sha256':hashlib.sha256(code.encode()).hexdigest(),'source_inverse_exact':True,'source_seam_count':len(seams),
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'affinity':sorted(os.sched_getaffinity(0))},
        'real_framework_imports':0,'GPU_calls':0,'actor_or_service_launched':False,'future_arm_outputs_read':False,
        'scope':'Actual source-derived head predicate/RPC and observer class executed with explicit stdlib fake runner/wrapper/CUDAGraph/generator and original-once delegates. Source inverse and exact argv checks. No CUDA arithmetic/capture fit/pointer/native sampler qualification inherited.'}
    worker.write(HERE/'e2b-decode-graph-actor-resume-20261008-CPU-proof-v2.json',result)
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))

if __name__=='__main__':main()

"""Real B1 MPK ONEPASS construction, gated before every lazy device import.

CPU import/validate_spec never imports Torch/Mirage or queries/initializes CUDA.
Only primary-dispatched GPU workers may call make_runtime with the pinned spec.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,os,re,sys

EXCLUDED_UUID='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'
IMAGE_ID='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
ART=Path('/alex/gemma_swe_artifacts')
LIFETIME_AUDITOR_SHA='352bbbaa5a54b11b4e2f5acba4e2841364922e823e95850573e27b2340fc7d7d'
COMMON_KEYS=('step','tokens','input_tokens','output_tokens','num_new_tokens','prompt_lengths','qo_indptr_buffer','paged_kv_indptr_buffer_0','paged_kv_indices_buffer_0','paged_kv_last_page_len_buffer_0','paged_kv_indices_snapshot_0')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_spec(path,expected_sha256,environ=None):
    env=os.environ if environ is None else environ
    path=Path(path)
    if sha(path)!=expected_sha256:raise ValueError('GPU-admitted spec SHA mismatch')
    spec=json.loads(path.read_text())
    if spec['schema']!='mirage-e2b-resident/v1' or spec['mode']!='onepass' or spec['role']!='e2b-fullgraph':
        raise ValueError('unsupported ONEPASS model screen')
    from admission import require_closed_onepass
    require_closed_onepass(spec)
    if (spec['num_workers'],spec['num_local_schedulers'],spec['num_remote_schedulers'],spec['use_cutlass_kernel'])!=(96,4,0,True) or spec.get('profiling') is not False or spec.get('resident_greedy') is not True:
        raise ValueError('explicit provisional W96/S4/CUTLASS resident candidate required')
    uuid=spec['GPU_uuid']
    if uuid!='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67':raise ValueError('physicalGPU1 only')
    if not re.fullmatch(r'GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',uuid) or uuid==EXCLUDED_UUID:
        raise ValueError('explicit permitted GPU UUID required; GPU6 excluded')
    if env.get('ADK_MPK_ADMITTED')!=spec['queue_label'] or env.get('CUDA_VISIBLE_DEVICES')!=uuid:
        raise PermissionError('primary GPU queue admission marker/single UUID required')
    if spec['image_id']!=IMAGE_ID or spec['context_length']!=32768 or spec['compaction_tokens']!=24576:
        raise ValueError('pinned native image/32K/24K policy required')
    w,s=spec['num_workers'],spec['num_local_schedulers']
    if type(w)is not int or type(s)is not int or not 1<=w<=160 or s<4 or s%4 or s>w or spec['num_remote_schedulers']!=0:
        raise ValueError('bounded explicit local worker/scheduler geometry required')
    if type(spec['use_cutlass_kernel']) is not bool:raise ValueError('pin actual compiled arithmetic backend choice')
    if w+s//4>256:raise ValueError('profiler global block tag overflow')
    for field in ('output_dir','trace_name'):
        p=Path(spec[field]).resolve()
        if not p.is_relative_to(ART):raise ValueError('runtime outputs must be on artifact disk')
    if not Path(spec['trace_name']).resolve().is_relative_to(Path(spec['output_dir']).resolve()):
        raise ValueError('trace must belong to this immutable run output directory')
    sources=spec['source_sha256']
    for field in ('input_path','reference_path','raw_state_path','frozen_gates_path','cache_manifest_path','resident_resource_audit','nsys_preflight_receipt','stage6_manifest_path','numeric_reuse_path'):
        if spec[field] not in sources:raise ValueError('unbound resident prerequisite: '+field)
    for name in ('admission.py','runner.py','trace_audit.py'):
        if str(Path(__file__).with_name(name).resolve()) not in sources:raise ValueError('resident source not pinned')
    if sha(Path(__file__).with_name('trace_audit.py'))!=LIFETIME_AUDITOR_SHA or spec['resident_trace_auditor_sha256']!=LIFETIME_AUDITOR_SHA:raise ValueError('versioned V15 lifetime auditor changed')
    python_root=Path(spec['mirage_python_path']).resolve()
    required_python=[str(python_root/'mirage'/name) for name in ('__init__.py','mpk/persistent_kernel.py','mpk/profiler_persistent.py','mpk/kv_planner.py')]
    for required in (str(Path(__file__).resolve()),spec['stage_extension_path'],spec['dependency_manifest_path'],spec['profiler_header_path'],spec['persistent_header_path'],spec['task_registry_header_path'],*required_python):
        if required not in sources:raise ValueError('factory/extension/dependency manifest must be pinned')
    for name,digest in sources.items():
        if sha(name)!=digest:raise ValueError('admitted source changed: '+name)
    manifest_path=Path(spec['stage6_manifest_path'])
    if sha(manifest_path)!='362dea6cb3a0c06f467cdc0516c06dd09c4e02f62bec45db2239a9dd613f837f':raise ValueError('exact sealed stage6 manifest required')
    stage=python_root.parent
    for relative,row in json.loads(manifest_path.read_text())['source_files'].items():
        candidate=(stage/relative).resolve()
        if not candidate.is_relative_to(stage) or sha(candidate)!=row['sha256']:raise ValueError('sealed stage6 bytes changed')
    numeric=json.loads(Path(spec['numeric_reuse_path']).read_text())
    for row in numeric['unchanged_original_operator_headers']:
        if sha(row['stage4'])!=row['sha256'] or sha(row['stage6'])!=row['sha256']:raise ValueError('original operation arithmetic changed; numerical reuse disallowed')
    deps=json.loads(Path(spec['dependency_manifest_path']).read_text());root=Path(deps['private_copy']).resolve()
    for name,digest in deps['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('private Python dependency changed')
    outputs=spec['outputs']
    if spec['role']=='e2b-fullgraph':
        if outputs!={'logits_softcap':{'shape':[1,262144],'dtype':'bfloat16'}}:raise ValueError('original E2B logits required')
    elif len(outputs)!=2 or any(x!={'shape':[1,64],'dtype':'bfloat16'} for x in outputs.values()):
        raise ValueError('original QAT two64-column BF16 tile outputs required')
    if spec.get('profiler_events_per_block')!=0:raise ValueError('resident legacy profiler must be disabled')
    return spec


@dataclass
class RuntimeBundle:
    runtime:object
    token:object
    position:object
    outputs:dict
    stream:object
    meta_tensors:dict
    profiler_tensor:object
    spec:dict



def make_runtime(spec_path,expected_spec_sha256,caller_stream,prompt_tokens,first_token):
    spec=validate_spec(spec_path,expected_spec_sha256) # BEFORE lazy device imports
    prompt=tuple(prompt_tokens)
    if not 1<=len(prompt)<32768 or any(type(t)is not int or not 0<=t<262144 for t in prompt) or type(first_token)is not int or not 0<=first_token<262144:
        raise ValueError('actual original public native prompt/first token required')
    if caller_stream is None:raise ValueError('actual existing caller CUDA stream required')
    deps=json.loads(Path(spec['dependency_manifest_path']).read_text())
    sys.path[:0]=[spec['mirage_python_path'],deps['private_copy']]
    import torch
    import mirage
    import mirage.core
    import graphviz,tg4perfetto
    for module in (graphviz,tg4perfetto):
        if not Path(module.__file__).resolve().is_relative_to(Path(deps['private_copy']).resolve()):
            raise ValueError('wrong unpinned Python dependency imported')
    from mirage.mpk.persistent_kernel import PersistentKernel
    from mirage.mpk.kv_planner import KVGroupSpec
    from mirage.mpk import profiler_persistent
    if Path(mirage.core.__file__).resolve()!=Path(spec['stage_extension_path']).resolve():
        raise ValueError('wrong Mirage extension imported')
    if not Path(mirage.__file__).resolve().is_relative_to(Path(spec['mirage_python_path']).resolve()):
        raise ValueError('wrong Mirage Python sources imported')
    if torch.cuda.device_count()!=1 or torch.cuda.current_device()!=0 or caller_stream.device.type!='cuda' or caller_stream.device.index!=0:
        raise ValueError('pinned constructor requires a single visible GPU/local device0 and existing caller stream')
    props=torch.cuda.get_device_properties(0)
    uuid='GPU-'+str(props.uuid).removeprefix('GPU-')
    if uuid!=spec['GPU_uuid'] or props.major*10+props.minor not in (89,120):raise ValueError('actual admitted GPU identity/architecture mismatch')
    if spec['num_workers']+spec['num_local_schedulers']//4>=props.multi_processor_count:
        raise ValueError('reserve scheduler SM headroom; measured occupancy gate remains separate')
    device=caller_stream.device;p=len(prompt);pages=(p+31)//32
    with torch.cuda.stream(caller_stream):
        meta={
          'step':torch.full((1,),p,dtype=torch.int32,device=device),
          'tokens':torch.zeros((1,32768),dtype=torch.int64,device=device),
          'input_tokens':torch.tensor([first_token],dtype=torch.int64,device=device),
          'output_tokens':torch.zeros((1,),dtype=torch.int64,device=device),
          'num_new_tokens':torch.ones((1,),dtype=torch.int32,device=device),
          'prompt_lengths':torch.tensor([p],dtype=torch.int32,device=device),
          'qo_indptr_buffer':torch.tensor([0,1],dtype=torch.int32,device=device),
          'paged_kv_indptr_buffer_0':torch.tensor([0,pages],dtype=torch.int32,device=device),
          'paged_kv_indices_buffer_0':torch.arange(1024,dtype=torch.int32,device=device),
          'paged_kv_last_page_len_buffer_0':torch.tensor([(p-1)%32+1],dtype=torch.int32,device=device),
          'paged_kv_indices_snapshot_0':torch.zeros((1024,),dtype=torch.int32,device=device),
        }
        meta['tokens'][0,:p]=torch.tensor(prompt,dtype=torch.int64,device=device)
        meta['tokens'][0,p]=first_token
        # The common page metadata satisfies constructor ABI only. Actual E2B
        # attention uses separately imported native contiguous owner caches.
        blocks=spec['num_workers']+spec['num_local_schedulers']//4
        profiler=None  # resident trace is bounded END[512,4] plus external Nsight
        token=meta['input_tokens']
        position=torch.tensor([p],dtype=torch.int64,device=device)
        outputs={name:torch.empty(tuple(desc['shape']),dtype=torch.bfloat16,device=device) for name,desc in spec['outputs'].items()}
        Path(spec['output_dir']).mkdir(parents=True,exist_ok=True)
        # Actual persistent profiler API decodes these task IDs; no invented
        # allocation API is assumed. Allocation follows native demo's uint64 ABI.
        registry={int(number):name for name,number in re.findall(r'\b(TASK_[A-Z0-9_]+)\s*=\s*(\d+)',Path(spec['task_registry_header_path']).read_text())}
        if spec['role']=='qat-two-tile' and registry.get(126)!='TASK_GEMMA31B_ORIGINAL_QAT_TILE':
            raise ValueError('actual original QAT task126 registry required')
        profiler_persistent.event_name_list.update(registry)
        runtime=PersistentKernel(mode='onepass',world_size=1,mpi_rank=0,
            num_workers=spec['num_workers'],num_local_schedulers=spec['num_local_schedulers'],num_remote_schedulers=0,
            max_seq_length=32768,max_num_batched_requests=1,max_num_batched_tokens=1,max_num_pages=1024,
            meta_tensors=meta,profiler_tensor=profiler,trace_name=spec['trace_name'],spec_decode_config=None,
            use_cutlass_kernel=spec['use_cutlass_kernel'],eos_token_id=-1,test_mode=False,do_sample=False,sampling_seed=42,
            kv_groups=[KVGroupSpec(block_size=32)],max_tokens_per_request=1)
    # Retain all real tensor objects. Model/cache references are retained by
    # actual attach_input during graph assembly; no replacement weights exist.
    return RuntimeBundle(runtime,token,position,outputs,caller_stream,meta,profiler,spec)

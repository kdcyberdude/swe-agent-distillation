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
COMMON_KEYS=('step','tokens','input_tokens','output_tokens','num_new_tokens','prompt_lengths','qo_indptr_buffer','paged_kv_indptr_buffer_0','paged_kv_indices_buffer_0','paged_kv_last_page_len_buffer_0','paged_kv_indices_snapshot_0')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_spec(path,expected_sha256,environ=None):
    env=os.environ if environ is None else environ
    path=Path(path)
    if sha(path)!=expected_sha256:raise ValueError('GPU-admitted spec SHA mismatch')
    spec=json.loads(path.read_text())
    if spec['schema']!='mirage-b1-onepass/v1' or spec['mode']!='onepass' or spec['role'] not in ('e2b-fullgraph','qat-two-tile'):
        raise ValueError('unsupported ONEPASS model screen')
    uuid=spec['GPU_uuid']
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
    python_root=Path(spec['mirage_python_path']).resolve()
    required_python=[str(python_root/'mirage'/name) for name in ('__init__.py','mpk/persistent_kernel.py','mpk/profiler_persistent.py','mpk/kv_planner.py')]
    for required in (str(Path(__file__).resolve()),spec['stage_extension_path'],spec['dependency_manifest_path'],spec['profiler_header_path'],spec['persistent_header_path'],spec['task_registry_header_path'],*required_python):
        if required not in sources:raise ValueError('factory/extension/dependency manifest must be pinned')
    for name,digest in sources.items():
        if sha(name)!=digest:raise ValueError('admitted source changed: '+name)
    deps=json.loads(Path(spec['dependency_manifest_path']).read_text());root=Path(deps['private_copy']).resolve()
    for name,digest in deps['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('private Python dependency changed')
    if spec['profiler_layout']!='global-split-blocks/v1' or 'PROFILER_INIT_LOGICAL' not in Path(spec['profiler_header_path']).read_text() or 'PROFILER_INIT_LOGICAL' not in Path(spec['persistent_header_path']).read_text():
        raise ValueError('actual split-profiler collision correction required')
    outputs=spec['outputs']
    if spec['role']=='e2b-fullgraph':
        if outputs!={'logits_softcap':{'shape':[1,262144],'dtype':'bfloat16'}}:raise ValueError('original E2B logits required')
    elif len(outputs)!=2 or any(x!={'shape':[1,64],'dtype':'bfloat16'} for x in outputs.values()):
        raise ValueError('original QAT two64-column BF16 tile outputs required')
    if not 1<=spec['profiler_events_per_block']<=8191:raise ValueError('profiler event-number limit')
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


    def prepare_trace(self,stem):
        # Called only within an admitted worker, before each actual graph launch.
        if os.environ.get('ADK_MPK_ADMITTED')!=self.spec['queue_label']:
            raise PermissionError('GPU admission marker expired')
        target=Path(stem).resolve()
        if not target.is_relative_to(Path(self.spec['output_dir']).resolve()):
            raise ValueError('trace must remain inside admitted run directory')
        import torch
        with torch.cuda.stream(self.stream):self.profiler_tensor.zero_()
        self.runtime.trace_name=str(target)

    def run_onepass(self):
        if os.environ.get('ADK_MPK_ADMITTED')!=self.spec['queue_label']:
            raise PermissionError('GPU admission marker expired')
        import torch
        import time
        first_observation=not getattr(self,'_raw_trace_saved',False)
        # The compiled launcher retains the original profiler pointer. Suppress
        # only the Python exports in PersistentKernel.__call__; keep all GPU
        # instrumentation, then export the completed first buffer below.
        original_profiler=self.runtime.profiler_tensor
        self.runtime.profiler_tensor=None
        started=time.monotonic_ns()
        try:
            with torch.cuda.stream(self.stream):self.runtime(default_stream=self.stream)
            self.stream.synchronize()
        finally:
            completed=time.monotonic_ns()
            self.runtime.profiler_tensor=original_profiler
        self.last_launch_wall_ns=completed-started
        if first_observation:
            trace=Path(self.runtime.trace_name).resolve()
            if not trace.is_relative_to(Path(self.spec['output_dir']).resolve()):
                raise ValueError('raw trace must remain inside admitted output directory')
            raw_path=Path(str(trace)+'.profiler.bin')
            metadata_path=Path(str(trace)+'.profiler.json')
            if raw_path.exists() or metadata_path.exists():raise ValueError('never overwrite raw profiler evidence')
            if str(self.profiler_tensor.dtype)!='torch.uint64':raise ValueError('raw profiler requires actual uint64 tensor')
            # Copy only after existing completion; do not launch more kernels or
            # export later model steps. Header entry remains verbatim.
            raw=self.profiler_tensor.detach().cpu().contiguous().numpy().astype('<u8',copy=False).tobytes(order='C')
            entries=self.profiler_tensor.numel()
            if len(raw)!=entries*8 or entries<1:raise ValueError('raw profiler byte capacity mismatch')
            metadata={'raw_sha256':hashlib.sha256(raw).hexdigest(),'header_word':int.from_bytes(raw[:8],'little'),
                      'buffer_entries':entries,'shape':list(self.profiler_tensor.shape),'dtype':'uint64','byte_order':'little',
                      'num_workers':self.spec['num_workers'],'num_local_schedulers':self.spec['num_local_schedulers'],
                      'num_remote_schedulers':self.spec['num_remote_schedulers'],'num_groups':1,
                      'profiler_events_per_block':self.spec['profiler_events_per_block'],'tracepath':str(trace),
                      'launch_started_monotonic_ns':started,'launch_completed_monotonic_ns':completed,
                      'wrap_bound_ns':2**32,'timestamp_wrap_bound_passed':0<=completed-started<2**32,
                      'factory_sha256':sha(Path(__file__)),'source_sha256':self.spec['source_sha256'],
                      'scope':'first completed actual runtime launch and private-stream synchronization only; excludes raw copy and deferred CSV/Perfetto export; no inferred GPU timing or wrap correction'}
            raw_path.write_bytes(raw)
            metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
            self._raw_trace_saved=True
            from mirage.mpk.profiler_persistent import export_to_csv,export_to_perfetto_trace
            export_to_perfetto_trace(self.profiler_tensor,str(trace)+'.perfetto-trace')
            export_to_csv(self.profiler_tensor,str(trace)+'.csv')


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
    output=Path(spec['output_dir']);output.mkdir(parents=True,exist_ok=True)
    (output/'device_geometry.json').write_text(json.dumps(dict(
        uuid=uuid,name=props.name,compute_capability=[props.major,props.minor],
        multi_processor_count=props.multi_processor_count,total_memory_bytes=props.total_memory,
        workers=spec['num_workers'],local_schedulers=spec['num_local_schedulers'],
        scheduler_blocks=spec['num_local_schedulers']//4,
        total_blocks=spec['num_workers']+spec['num_local_schedulers']//4,
        scope='Actual admitted device properties and requested split-kernel geometry; no occupancy or performance claim'),indent=2)+'\n')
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
        profiler=torch.zeros((1+2*spec['profiler_events_per_block']*blocks,),dtype=torch.uint64,device=device)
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

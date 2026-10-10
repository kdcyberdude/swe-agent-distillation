"""Bounded source-only cache-reader guards; reserved outputs are never writable."""
import ast
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import ModuleType

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'sft31-current-gate-up-base-cache-resume-20261010-'
BW = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'


def load(path, name):
    value = ModuleType(name); value.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(value))
    return value


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def rejects(call):
    try: call()
    except ValueError: return True
    raise AssertionError('Expected source guard rejection')


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,) * 2); resource.setrlimit(resource.RLIMIT_CPU, (115,115))
    sys.dont_write_bytecode=True
    sys.pycache_prefix=str(H/(P+'NEVER_CREATED_SOURCE_PYC'))
    tempfile.tempdir='/tmp'
    outputs = {H / (P + n) for n in ('actual-reader-preparation-v1.json','actual-reader-proof-v1.json')}
    opened = {}; temporary_roots = []
    original_temporary = tempfile.TemporaryDirectory
    class DeclaredTemporary(original_temporary):
        def __enter__(self):
            name = super().__enter__(); temporary_roots.append(Path(name).resolve()); return name
    tempfile.TemporaryDirectory = DeclaredTemporary
    native_source = ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py'
    def audit(event, args):
        if event == 'import': assert args[0].split('.')[0] not in ('torch','triton','numpy','transformers','safetensors')
        if event != 'open' or not isinstance(args[0], (str,bytes)): return
        path = Path(os.fsdecode(args[0])).resolve(); mode, flags = args[1:3]
        writing = (isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert path in outputs or any(path.is_relative_to(root) for root in temporary_roots), 'Reserved output writes forbidden: '+str(path)
            return
        if not path.is_relative_to(ROOT) or not path.is_file(): return
        assert path.is_relative_to(H) or path == native_source
        assert path.suffix in ('.py','.json','.md') and '/results/' not in str(path)
        assert not any(n in path.name for n in ('actual-source-closure','actual-runtime-closure','actual-finite-closure','actual-reader-failure'))
        opened[str(path)] = opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values()) <= 32*2**20
    sys.addaudithook(audit)
    wrapper = load(H / (P+'actual-reader-v1.py'), 'source_only_cache_reader')
    reader, provider = wrapper.load()
    composed = []; saved = reader.compile
    def capture(source, filename, *args, **kwargs):
        composed.append((filename,source)); return saved(source,filename,*args,**kwargs)
    reader.compile = capture
    runtime, helpers, _, controller, worker = reader.bind()
    provider_bytes = reader._provider_bytes
    assert wrapper.MLP_FORWARD_SHA in runtime.mlp.__code__.co_consts
    assert '02b08e154295bd2d93be83394f0f25c864d63e80621833d2e2d968c493193b6b' in runtime.mlp.__code__.co_consts
    compiled_layer=inspect.getclosurevars(runtime.layer).nonlocals['layer']
    assert 'Actual work/device/stream and separatePG cleanup counts' in compiled_layer.__code__.co_consts
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in next(s for f,s in composed if f.endswith(':whole_TP_runtime_inverse'))
    reserved=[reader.ROOT_REVIEW,reader.SOURCE,reader.OUTPUT,reader.FINITE_GATE,reader.FINITE,H/(P+'actual-reader-failure-v1.json')]
    for path in reserved:
        for mode,flags in [('x',os.O_WRONLY|os.O_CREAT),('w',os.O_WRONLY|os.O_TRUNC),('a',os.O_WRONLY|os.O_APPEND)]:
            try:audit('open',(str(path),mode,flags))
            except AssertionError:pass
            else:raise AssertionError('Reserved write admission was not rejected')
    class SourceMeta:
        def read(self,path,expected=None):
            raw=path.read_bytes()
            if expected is not None: assert hashlib.sha256(raw).hexdigest()==expected['sha256']
            return json.loads(raw)
        def pinned(self,ref): assert pin(Path(ref['path']))==ref;return self.read(Path(ref['path']))
    wrapper.prepared_workload(SourceMeta(),reader)
    protected = []
    for key in ('original_corpus','budget','checkpoint_identity','inner_mlp_replay','strict_attention_backward','resource_proposal'):
        class Wrong(SourceMeta):
            def read(self,path,expected=None):
                value=super().read(path,expected)
                if path.name==P+'prepare-integration-v2.json': value[key]={'source_only_unearned_change':True}
                return value
        rejects(lambda:wrapper.prepared_workload(Wrong(),reader));protected.append(key)
    assert pin(Path(wrapper.ROOT_HELPER['path']))==wrapper.ROOT_HELPER
    mlp = load(H/'sft31-current-sharded-MLP-replay-resume-20261010-installer-v1.py','exact_installer_forward_derivation')
    binding = load(H/(P+'binding-v2.py'),'exact_cache_forward_derivation')
    original=mlp.candidate.ORIGINAL.read_text();before=mlp.candidate.forward_source(original)
    after=binding.mlp_forward_source(before,wrapper.change)
    assert hashlib.sha256(before.encode()).hexdigest()=='a7e6f4181d9c93cbf53c764df3b2edbde0b5627cf305d56db9fc304d3d3a79d9'
    assert hashlib.sha256(after.encode()).hexdigest()==wrapper.MLP_FORWARD_SHA
    assert hashlib.sha256(mlp.candidate.candidate_source(original).encode()).hexdigest()=='02b08e154295bd2d93be83394f0f25c864d63e80621833d2e2d968c493193b6b'
    c=worker.cache_counts(6)
    assert (c['hits'],c['misses'],c['actual_equal_checks'],c['cached_grouped_pairs'],c['private_VJPs'])==(1680,1680,3360,840,4900)
    cache=dict(hits=1680,misses=1680,actual_equal_checks=3360,roles=['gate_proj','up_proj'],peak_bytes=11333468160,
        input_peak_bytes=1259274240,bytes=0,input_bytes=0,unconsumed_retired=0,blocked=False,failures=[],fit_qualified=False,performance_qualified=False)
    group=dict(cached_pairs=840,cached_equal_checks=1680,native_logical_slices_avoided=1680,logical_slice_calls=1680,
        full_group_GEMMs=840,sibling_hits=840,source_guard_failures=0,input_guard_misses=0,methods_restored=True,
        retained_cache_empty_after_close=True,new_VJP_arithmetic=False)
    raw=[{'stats':{'layer_protocol':{'gate_up_base_cache':copy.deepcopy(cache)}}} for _ in range(6)]
    groups=[copy.deepcopy(group) for _ in range(6)]
    plan={'expected_cache_counts':c,'gate_up_base_cache':{'cap_bytes_per_rank':11333468160}}
    old_read=getattr(worker,'read',None)
    worker.read=lambda path:{'stats':{'reuse':groups[int(path.name.split('rank')[1].split('.')[0])]}}
    controller['verify_cache'](Path('/source_only_nonexistent'),plan,raw,6)
    negatives=[]
    for key,value in [('actual_equal_checks',3359),('hits',1679),('bytes',2),('input_bytes',2),('unconsumed_retired',1),('blocked',True),('failures',['failed']),('peak_bytes',11333468161)]:
        wrong=copy.deepcopy(raw);wrong[0]['stats']['layer_protocol']['gate_up_base_cache'][key]=value
        rejects(lambda:controller['verify_cache'](Path('/source_only_nonexistent'),plan,wrong,6));negatives.append('cache_'+key)
    for key in ('cached_pairs','cached_equal_checks','native_logical_slices_avoided','logical_slice_calls','full_group_GEMMs','sibling_hits'):
        previous=groups[0][key];groups[0][key]-=1
        rejects(lambda:controller['verify_cache'](Path('/source_only_nonexistent'),plan,raw,6));groups[0][key]=previous;negatives.append('group_'+key)
    if old_read is not None: worker.read=old_read
    else: del worker.read
    contract={key:True for key in ('GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0','leases_released')}
    contract.update(cost=reader.COST,job_label=reader.JOB_LABEL,reader=pin(H/(P+'actual-reader-v1.py')),
        lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE)
    class ContractMeta:
        calls=0
        def pinned(self,ref):self.calls+=1
    for key in contract:
        meta=ContractMeta();rejects(lambda:wrapper.root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert meta.calls==0
    # Reuse exact export/physical-entry control functions, selecting only cache names.
    control_path=H/(BW+'actual-reader-proof-v7.py')
    control=load(control_path,'frozen_source_only_entry_export_controls')
    source=control_path.read_text();namespace={**vars(control),'H':H,'P':P}
    for name in ('failure_source','physical_entry','export_controls'):
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        body=ast.get_source_segment(source,node).replace('-v7','-v1').replace('backward_prefetch_original6_reader_failure_v7','gate_up_cache_original6_reader_failure_v1')
        exec(compile(body,'<exact_owned_control_name_inverse>','exec'),namespace)
    entry=namespace['physical_entry'](wrapper,reader,provider,contract)
    export=namespace['export_controls'](wrapper,reader,provider)
    previous=sys.argv;sys.argv=['source_only_default_off']
    try:
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile((H/(P+'actual-reader-v1.py')).read_bytes(),'<physical_cache_default_off>','exec'),{'__name__':'__main__','__file__':str(H/(P+'actual-reader-v1.py'))})
        assert json.loads(stream.getvalue())=={'default_off':True,'payload_bytes':0,'GPU_calls':0}
    finally:sys.argv=previous
    finite=next(s for f,s in composed if f.endswith(':whole_Adam6_finite_inverse'))
    inherited=json.loads((H/(BW+'actual-reader-preparation-v6.json')).read_bytes())
    assert hashlib.sha256(finite.encode()).hexdigest()==inherited['unchanged_finite_source_sha256']
    assert reader.COST==inherited['future_cost']
    gates=dict(exact_frozen_sources_and_helpers=True,complete11keys_before_provider_reads=True,physical_main_preclose_and_defaultoff=True,
        all_reserved_output_writes_blocked=True,source_control_outputs_declared_temporary_only=True,
        every_unearned_Ready_workload_field_exact=True,protected_negative_controls=True,
        exact_cache_controller_counts_witnesses_and_retirement=True,cache_and_group_negative_controls=True,
        exact_two_MLP_forward_seams_and_module_hash=True,canonical_TPv5_rank_map_and_exact_earned_compare=True,
        unchanged_original_Adam6_finite_source_and_cost=True,tiny_gate_absent_on_validation_failure=True,
        tiny_gate_preserved_on_later_export_failure=True,all_actual_execution_and_qualification_held=True)
    future={key:str(H/(P+suffix)) for key,suffix in (('GPU_AP','admitted-integration-v2.json'),('GPU_MF','queue-manifest-integration-v2.json'),
        ('GPU_source_admission','root-actual-admission-v2.json'),('root_source_review','root-source-review-v2.json'),
        ('independent_learner_review','independent-learner-review-v2.json'),('independent_reader_review','independent-reader-review-v1.json'))}
    result=dict(schema='gate_up_base_cache_original6_actual_reader_source_preparation_v1',passed=True,utc=datetime.now(timezone.utc).isoformat(),
        source_only=True,default_off=True,dispatch_allowed=False,reader=pin(H/(P+'actual-reader-v1.py')),proof=pin(Path(__file__)),
        GPU_worker=pin(H/(P+'worker-v2.py')),GPU_controller=pin(H/(P+'controller-v2.py')),
        guide=pin(H/(P+'actual-reader-guide-v1.md')),GPU_PREP=pin(H/(P+'prepare-integration-v2.json')),root_admission_helper=wrapper.ROOT_HELPER,
        future_actual_evidence_paths=future,future_root_review=str(reader.ROOT_REVIEW),future_job_label=reader.JOB_LABEL,future_cost=reader.COST,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
            'prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3','-B',str(H/(P+'actual-reader-v1.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        gates=gates,protected_negative_controls=protected,cache_negative_controls=negatives,physical_entry_control=entry,export_controls=export,
        expected=dict(productive_updates=6,raw_gathers=827,async_gathers=413,synchronous_gathers=414,protocol_broadjoins=1661,
            slot_epochs=[617,210],Adam_scalars=1320,finite_payload_bytes=351104240,cache=c),
        MLP_forward_body=dict(bytes=len(after.encode()),sha256=wrapper.MLP_FORWARD_SHA,original_sha256=hashlib.sha256(before.encode()).hexdigest(),
            candidate_module_sha256='02b08e154295bd2d93be83394f0f25c864d63e80621833d2e2d968c493193b6b',two_seam_exact_inverse=True),
        reused_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),reused_controls=pin(H/(BW+'actual-reader-preparation-v6.json')),
        reused_source_control_functions=pin(control_path),composed_provider_bytes=provider_bytes,
        source_metadata_pins={path:dict(bytes=Path(path).stat().st_size) for path in opened},
        resource_receipt=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_limit_bytes=4<<30,wall_limit_seconds=120,
            source_metadata_read_bytes=sum(opened.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_runtime_reads=0,actual_source_archive_reads=0,actual_model_payload_reads=0,actual_finite_passes=0,GPU_calls=0,
        qualification=inherited['qualification'],scope='Source guards and contract examples only; actual fresh cache source/archive/runtime/finite closure requires root-reviewed successful C0 and released leases. No new runtime chronology is claimed.')
    body=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();assert len(body)<=32*2**10
    for path in outputs:path.write_bytes(body)
    print(json.dumps({'passed':True,'gates':len(gates),'preparation':pin(H/(P+'actual-reader-preparation-v1.json')),'resource':result['resource_receipt']}))


if __name__=='__main__':main()

"""Bounded source-only resource delta proof; generated JSON is not runtime evidence."""
import ast
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType, ModuleType, SimpleNamespace as NS

H = Path(__file__).resolve().parent
P = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
ROOT = H.parents[2]


def load(path, name):
    value = ModuleType(name); value.__file__ = str(path)
    exec(compile(path.read_text(), str(path), 'exec'), vars(value))
    return value


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def source_row_bound():
    # Evaluate only the actual scalar serialization schema with maximum-width
    # primitive collaborators. No model/tensor/energy interface is called.
    snapshot = H / 'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py'
    source = snapshot.read_text(); tree = ast.parse(source)
    row_node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'row' for t in n.targets)
                    and isinstance(n.value, ast.Dict))
    large = 1.7976931348623157e308; integer = 2**64-1
    board = dict(method='NVML cumulative GPU board energy', seconds=large,
        per_gpu_joules={'GPU-' + str(i)*36: large for i in range(6)}, joules=large,
        mean_gpu_board_watts=large, scope='selected GPU boards, includes idle/waiting; excludes CPU, RAM and PSU losses')
    ns = dict(repetition=512, profiled=False,
        phases={key: large/8 for key in ('forward_seconds','backward_seconds','gradient_validation_clip_seconds','optimizer_seconds','final_sync_wait_seconds')},
        step_started_utc='2026-10-10T14:00:00.000000+00:00', datetime=datetime, timezone=timezone,
        board=board, tensors=[([0]*1952,[0]*1952)], losses=[large], world=6,
        gradients=NS(hexdigest=lambda:'f'*64), norm=large, observed_optimizer_step=512,
        nonzero_a_gradients=220, torch=NS(cuda=NS(max_memory_allocated=lambda:integer,max_memory_reserved=lambda:integer)),
        phase_energy={'forward':[board], 'backward':[board]})
    exec(compile(ast.Module(body=[row_node],type_ignores=[]),'<unchanged_scalar_row_schema>','exec'),ns)
    row=ns['row']
    native = ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    native_tree=ast.parse(native.read_text())
    metrics=next(n.value for n in native_tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='_METRICS' for t in n.targets))
    cache_node=next(n for n in native_tree.body if isinstance(n,ast.FunctionDef) and n.name=='cache_readout')
    cache_ns=dict(_METRICS={key.value:integer for key in metrics.keys},_CPU_CACHE={},
        _GPU_CACHE={i:{'layer':59,'items':{}} for i in range(6)},CPU_LIMIT_BYTES=integer,GPU_LAYER_LIMIT_BYTES=integer,
        _CPU_PREPARED_MIRROR_ENABLED=False,_NO_CPU_MIRROR_DEVICE=5,_CPU_INPUT_LAYOUT_CACHE_ENABLED=False,
        _CPU_INPUT_LAYOUT_LAYER=59,_CPU_INPUT_LAYOUT_CACHE={})
    exec(compile(ast.Module(body=[cache_node],type_ignores=[]),str(native)+':scalar_schema','exec'),cache_ns)
    row['native_prepared_cache_observation']=cache_ns['cache_readout']()
    row.update(batch_index=5,batch_sha256='f'*64,global_input_tokens=integer,global_target_tokens=integer,
        useful_linear_head_lora_ple_flops=large,algorithmic_attention_forward_and_backward_flops_estimate=large,
        useful_model_training_flops_estimate=large,root_complete_seconds=900.,root_complete_nanoseconds=900*10**9)
    encoded=len(json.dumps(row,indent=8,allow_nan=False).encode())
    assert encoded<16384
    return dict(actual_row_schema_serialized_bytes=encoded,conservative_row_bytes=16384,
        fixed_one_sequence_per_rank=True,conservative_six_board_energy_and_cache_maps=True,
        source_pins=[pin(snapshot),pin(native)],synthetic_scalar_schema_only=True)


def stress(reader, runtime, raw_bytes):
    start=time.monotonic(); reads=[]; files={}
    max_row=dict(ordinal=60535,generation=0,phase_serial=1026,phase='backward',visit=59,
        layer=59,slot=1,slot_epoch=60535,bytes=300367872,shard_bytes=50061312,**{'async':False})
    fixture={'stats':{'two_buffer_prefetch':{'issue_ledger':[max_row]*60535}},'padding':''}
    size=len(json.dumps(fixture,indent=2).encode());fixture['padding']='x'*(raw_bytes-size)
    raw_blob=json.dumps(fixture,indent=2).encode();assert len(raw_blob)==raw_bytes;del fixture
    for rank in range(6):files[f'raw-resident-route-rank{rank}.json']=(raw_bytes,raw_blob)
    target=reader.COST['metadata_source_bytes']-reader._provider_bytes-2**20
    remainder=target-6*raw_bytes
    def blob(size):return ('{"padding":"'+'x'*(size-14)+'"}').encode()
    index=0
    while remainder:
        size=min(remainder,96*2**20 if index==0 else 4*2**20)
        name='result.json' if index==0 else f'generated-fixed-metadata-{index}.json'
        data=blob(size);assert len(data)==size;files[name]=(size,data);remainder-=size;index+=1
    generated=sum(size for size,data in files.values());assert generated<=256*2**20
    class MemoryPath:
        def __init__(self,path):self.value=str(path);self.name=Path(self.value).name;self.suffix=Path(self.value).suffix
        def __str__(self):return str(ROOT/self.name)
        def resolve(self):return self
        def is_relative_to(self,root):return True
        def stat(self):return NS(st_dev=1,st_ino=1,st_size=files[self.name][0],st_mtime_ns=1)
        def read_bytes(self):reads.append(self.name);return files[self.name][1]
    wrapped=runtime.Metadata.read; original=inspect.getclosurevars(wrapped).nonlocals['original_read']
    replacement=FunctionType(original.__code__,{**original.__globals__,'Path':MemoryPath},original.__name__,original.__defaults__,original.__closure__)
    def cell(value):return (lambda:value).__closure__[0]
    closure=tuple(cell(replacement) if name=='original_read' else item for name,item in zip(wrapped.__code__.co_freevars,wrapped.__closure__))
    actual=FunctionType(wrapped.__code__,{**wrapped.__globals__,'Path':MemoryPath},wrapped.__name__,wrapped.__defaults__,closure)
    meta=runtime.Metadata()
    for name in files:actual(meta,name)
    assert meta.bytes==generated and meta.bytes+reader._provider_bytes<reader.COST['metadata_source_bytes']
    accepted_reads=len(reads)
    files['overflow.json']=(4*2**20,None)
    try:actual(meta,'overflow.json')
    except ValueError:pass
    else:raise AssertionError('Metadata/provider budget overflow accepted')
    assert len(reads)==accepted_reads
    negatives=[]
    for name,size in [('raw-resident-route-rank0.json',32*2**20+1),('ordinary.json',4*2**20+1),('result.json',96*2**20+1),('raw-resident-route-rank6.json',4*2**20+1)]:
        files[name]=(size,None);fresh=runtime.Metadata();count=len(reads)
        try:actual(fresh,name)
        except ValueError:pass
        else:raise AssertionError('Per-file metadata cap accepted: '+name)
        assert len(reads)==count;negatives.append(name)
    result=dict(generated_metadata_logical_bytes=generated,provider_bytes=reader._provider_bytes,
        parsed_six_raw_ledgers=True,rows_per_raw=60535,raw_bytes_per_file=raw_bytes,
        accepted_named_metadata_reads=accepted_reads,aggregate_overflow_rejected_before_read=True,
        specific_perfile_overflows_rejected_before_read=negatives,temporary_disk_bytes=0,
        wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_runtime_or_payload_evidence=False)
    meta.values.clear();meta.pins.clear();files.clear();del raw_blob;gc.collect()
    return result


def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110));signal.alarm(115)
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/NEVER_CREATED_SR_RESOURCE_PROOF_PYC'
    opened={}
    allowed={ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'}
    def audit(event,args):
        if event=='import':assert not args[0].startswith(('torch','triton','numpy','safetensors','transformers'))
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(args[0]).resolve();mode=args[1]
        if not path.is_relative_to(ROOT) or not path.is_file():return
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==H/(P+'preparation-v3.json');return
        assert path in allowed or path.is_relative_to(H) and path.suffix in ('.py','.json','.md')
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*2**20
    sys.addaudithook(audit)
    previous_path=H/(P+'preparation-v2.json');previous=json.loads(previous_path.read_text())
    assert pin(previous_path)['sha256']=='bf87166737885f7657765513f4dd7fffbd69cb4b116d3299c8e56c57d2cdf709'
    assert previous['passed'] and all(previous['gates'].values())
    w=load(H/(P+'reader-v3.py'),'actual_SR_resource_successor');r=w.load();captured=[]
    def capture(source,filename,*args,**kwargs):captured.append((filename,source));return compile(source,filename,*args,**kwargs)
    r.compile=capture;runtime,*_=r.bind()
    w2=load(H/(P+'reader-v2.py'),'frozen_SR2_control');r2=w2.load();captured2=[]
    def capture2(source,filename,*args,**kwargs):captured2.append((filename,source));return compile(source,filename,*args,**kwargs)
    r2.compile=capture2;r2.bind()
    actual=next(source for filename,source in captured if filename.endswith(':whole_TP_runtime_inverse'))
    old=next(source for filename,source in captured2 if filename.endswith(':whole_TP_runtime_inverse'))
    assert w.change(old,[(w._v3_cap_before,w._v3_cap_after)])==actual
    for suffix in (':whole_P2_Adam6_ledger_inverse',':whole_Adam6_finite_inverse'):
        assert next(src for filename,src in captured if filename.endswith(suffix))==next(src for filename,src in captured2 if filename.endswith(suffix))
    assert r.COST=={**r2.COST,'metadata_source_bytes':256*2**20,'source_meta_bytes':384*2**20,'raw_route_metadata_bytes':32*2**20}
    assert '_root_review_contract(review, meta)' in r._composed_source
    bound=source_row_bound()
    projection=dict(one_authorized_prior_raw_JSON_bytes=288429,one_authorized_prior_raw_JSON_sha256='6c9473755ba1b188f8cfe0f61bafaceca70c38702693fab876892c0bf15a3713',prior_raw_gathers=827,
        nonledger_bytes=24901,max_issue_row_increment_bytes=327,max_N=512,max_raw_gathers=60535,
        nonledger_growth_overestimate_multiplier=74,raw512_bound_bytes=21637626,
        root_retained_original6_metadata_baseline_bytes=15861488,root_retained_finite_header_source_bytes=0,
        additional_fixed_metadata_reserve_bytes=15861488,
        trajectory_all6_bound_bytes=6*513*bound['conservative_row_bytes'],
        fill_all6_bound_bytes=6*180*513*24,manual_calls_all6_reserve_bytes=6*2**20,
        root_summary_and_compact_controller_growth_reserve_bytes=8*2**20,
        raw_JSON_actual_reads_in_this_proof=0,prior_authorized_raw_reads=1,
        fixed_source_and_provider_baseline_reserved_twice=True,
        controller_emits_compact_counts_only_no_duplicate_issue_ledgers=True,row_schema=bound)
    projection['metadata512_bound_bytes']=6*projection['raw512_bound_bytes']+2*15861488+projection['trajectory_all6_bound_bytes']+projection['fill_all6_bound_bytes']+projection['manual_calls_all6_reserve_bytes']+projection['root_summary_and_compact_controller_growth_reserve_bytes']
    assert projection['metadata512_bound_bytes']<r.COST['metadata_source_bytes']
    result_stress=stress(r,runtime,projection['raw512_bound_bytes'])
    assert not any(name.split('.')[0] in ('torch','triton','numpy','safetensors','transformers') for name in sys.modules)
    sources={path:pin(Path(path))['sha256'] for path in list(opened)}
    gates=dict(frozen_V2_22_scalar_rank_map_root_and_export_controls_reused=True,
        whole_V2_reader_resource_inverse=True,actual_runtime_only_specific_stat_cap_delta=True,
        other4MiB_result96MiB_and_exact_raw_rank0to5_only=True,
        actual_prefetch_and_finite_sources_unchanged=True,canonical_TPv5_and_upfront_complete_root_contract_retained=True,
        cost256_metadata128_source384_aggregate_exact_other_costs_unchanged=True,
        source_scalar_row_and_all6_nonraw_growth_reserves_pass=True,projected_N512_total_below256MiB=True,
        actual_Metadata_read_parses_generated_budget_with_six_maximum_raw_ledgers=True,
        all_perfile_and_aggregate_caps_reject_before_read=True,no_actual_model_archive_runtime_payload_or_GPU_reads=True)
    receipt=dict(schema='sustained_reader_bounded_metadata_resource_preparation_v3',passed=True,gates=gates,
        utc=datetime.now(timezone.utc).isoformat(),source_only=True,default_off=True,dispatch_allowed=False,
        reader=pin(H/(P+'reader-v3.py')),proof=pin(Path(__file__).resolve()),guide=pin(H/(P+'guide-v3.md')),
        reused_V2_preparation=pin(previous_path),reviewed_source_sha256=sources,resource_projection=projection,
        generated_resource_stress=result_stress,future_cost=r.COST,future_root_review=str(r.ROOT_REVIEW),future_job_label=r.JOB_LABEL,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','timeout','60','/usr/bin/python3','-B',str(H/(P+'reader-v3.py')),'--run','--leases-released','--root-review',str(r.ROOT_REVIEW)],
        new_protected_workload_fields=[],framework_imports=0,GPU_calls=0,queue_calls=0,actual_closure_invocations=0,
        actual_model_payload_reads=0,actual_source_archive_reads=0,actual_runtime_JSON_reads=0,generated_fixture_disk_bytes=0,
        qualification=previous['qualification'],independent_review_held=True,
        declared_resource_proof_cost=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=4<<30,wall_seconds=120,source_metadata_bytes=32*2**20,generated_data_bytes=256*2**20,temporary_disk_bytes=300*2**20),
        resource_receipt=dict(source_metadata_open_logical_bytes=sum(opened.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        scope='Resource serialization/projection and actual Metadata.read over generated JSON only. No hardware training performance, runtime closure, finite payload or quality claim; all actual root admission held.')
    path=H/(P+'preparation-v3.json');assert not path.exists();path.write_text(json.dumps(receipt,indent=2)+'\n');signal.alarm(0)
    print(json.dumps(dict(passed=True,gates=len(gates),projection_bytes=projection['metadata512_bound_bytes'],stress=result_stress,resources=receipt['resource_receipt'])))


if __name__=='__main__':main()

"""Held original-selected6 versus mapped-hot7 update8 endpoint; no middle score."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import resource
import signal
import sys

import sft31_packed_gpu_retention_sft_resume_20261008 as original

HERE, ROOT, require, read, sha, write = (original.HERE, original.ROOT, original.require,
    original.read, original.sha, original.write)
STEM = 'sft31-time-to-equivalent-quality-resume-20261008-'
PREP, ADMITTED = HERE/(STEM+'preparation-v1.json'), HERE/(STEM+'admitted-plan-v1.json')
ENDPOINTS = {'control': 6, 'retain': 8}
LABELS = {arm:'sft31_equivalent_quality_'+('selected6' if arm=='control' else 'mapped8')+'_resume_20261008_v1' for arm in ENDPOINTS}
_path = HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-worker-v1.py'
_spec = importlib.util.spec_from_file_location('frozen_mapped_hot7_six_worker_for_endpoint', _path)
mapped = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mapped)
SOURCE_SHA, LEASE_SHA = mapped.SOURCE_SHA, mapped.LEASE_SHA
ORIGINAL_QUEUED, QUEUED_ROUTES, lease, routed = mapped.ORIGINAL_QUEUED, mapped.QUEUED_ROUTES, mapped.lease, mapped.routed
layout_validation_closure = mapped.layout_validation_closure


def instrument_source(source):
    """Preserve original scorer body; add only cache ownership scope and clear."""
    changed = mapped.ORIGINAL_INSTRUMENT(source)
    score = mapped.QUALITY_SCORE
    require(changed.count(score)==1, 'Exact original common-native scorer')
    wrapped = '        with _quality_native_cache_context():\n' + '\n'.join('    '+line for line in score.splitlines())
    changed = changed.replace(score, wrapped, 1)
    require(changed.replace(wrapped, score, 1)==mapped.ORIGINAL_INSTRUMENT(source), 'Fresh original initial and terminal scorer byte inverse')
    require('_quality_initial_reference_records' not in changed, 'No inherited initial score')
    return changed


def plan_structure(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)-set(prep)=={'root_source_admission'}, 'Root endpoint admission only')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256','layout_validation_gate'):
            require(plan[key]==value, 'Protected endpoint field: '+key)


def admission(path):
    require(path.resolve()==ADMITTED, 'Exact prospective endpoint AP')
    prep, plan = read(PREP), read(path)
    plan_structure(prep,plan)
    review=plan['root_source_admission']
    require(set(review)=={'path','sha256'} and sha(review['path'])==review['sha256'], 'Exact root review')
    closure={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256'],**mapped.layout_validation_closure(plan)}
    require(plan['source_sha256']==closure, 'Original source + root + earned shared validation closure')
    for name,digest in closure.items(): require(sha(name)==digest, 'Pinned source: '+name)
    require(plan['endpoint_updates']==ENDPOINTS and plan['budget']=={
        'CPU_threads':24,'worker_threads':4,'host_RAM_GiB':208,'worker_seconds':1200,'queue_seconds':1230,
        'GPU_memory_MiB':{'0':30720,'1':30720,'2':22528,'3':22528,'4':22528,'5':30720},'allocator_reserve_MiB':1024}, 'Original caps and declared time-only envelope')
    require(set(plan['queue_templates'])==set(LABELS.values()), 'No conditional10 job admitted by stage1')
    return plan


def queued_leases(output,plan,plan_path,arm):
    template=plan['queue_templates'][LABELS[arm]]
    require(template['command']==[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        str(Path(__file__).resolve()),'--run','--plan',str(ADMITTED),'--mode',arm,'--output','{output}'], 'Exact source-bound current arm command')
    resources={key:template[key] for key in ('cpu_threads','worker_threads','max_ram_gib','timeout_seconds','max_gpu_memory_mib')}
    require(resources==dict(cpu_threads=24,worker_threads=4,max_ram_gib=208,timeout_seconds=1230,
        max_gpu_memory_mib=plan['budget']['GPU_memory_MiB']), 'Exact original ancestor resources')
    view={**plan,'uuids':plan['GPU_UUIDs'],'resources':resources,
        'lease_provenance':dict(job_label=LABELS[arm],preparation_path=str(PREP))}
    verify,digest=mapped.routed(mapped.ORIGINAL_QUEUED,mapped.QUEUED_ROUTES,dict(vars(mapped.lease)))
    value=verify(output,view,plan_path,__file__)
    return {**value,'queued_wrapper_source_sha256':digest,
        'ownership_scope':'Seven OFD FLOCKs on exact direct torchrun ancestor; no rank-local inherited FD claim',
        'resource_projection':resources}


def mapped_context(native,norms,plan):
    """Use earned mapped/hot7 body, changing only endpoint metadata/boundary."""
    endpoint=ENDPOINTS['retain']
    routes=(
        ("stats['explicit_update_clears'] in (1,7)", "stats['explicit_update_clears'] in (1,"+str(endpoint+1)+")",1),
        ("stats['initial_NLL_reference'] = _INITIAL_REFERENCE_RECEIPT", "stats['fresh_initial_NLL'] = True",1),
    )
    mapped.prior.ADMITTED=ADMITTED
    context,_=mapped.routed(mapped.hot7_context,routes,dict(vars(mapped)))
    # The routed generator owns its own globals; use that same scalar context.
    globals_=context.__wrapped__.__globals__
    @contextmanager
    def quality_context():
        require(globals_['_ACTIVE_QUALITY_CONTEXT'] is not None,'Actual original training cache boundary')
        with globals_['_ACTIVE_QUALITY_CONTEXT']():yield
    return context(native,norms,True),quality_context


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--mode',choices=tuple(ENDPOINTS));parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0}');return
    require(args.plan and args.mode and args.output,'Explicit admitted endpoint')
    plan=admission(args.plan);n=ENDPOINTS[args.mode];argv=plan['worker_arguments_by_arm'][args.mode]
    require(argv.count('--repeats')==1 and argv[argv.index('--repeats')+1]==str(n)
        and '--profile' not in argv and '--capture-attention' not in argv, 'Unprofiled original endpoint argv')
    require(os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs'] and len(os.sched_getaffinity(0))==24
        and os.environ.get('OMP_NUM_THREADS')=='4','Exclusive all6/original24CPU math4')
    leases=queued_leases(args.output,plan,args.plan,args.mode)
    args.output.mkdir(parents=True,exist_ok=True)
    rank=int(os.environ['RANK'])
    write(args.output/f'lease-startup-rank{rank}.json',dict(rank=rank,rank_PID=os.getpid(),mode=args.mode,
        endpoint_updates=n,entry_sha256=sha(__file__),original_worker_sha256=mapped.SOURCE_SHA,
        lease_helper_sha256=mapped.LEASE_SHA,plan_sha256=sha(args.plan),framework_imports=0,GPU_calls=0,
        queue_ancestor_lease_witness=leases))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Declared1200s endpoint child')))
    signal.alarm(1200)
    sys.path[:0]=[str(HERE.parent),str(ROOT/'grpo_workstation_lab/adapters')]
    from energy import BoardEnergy
    board=BoardEnergy([plan['GPU_UUIDs'][rank]]);whole_start=board.snapshot()
    import torch
    torch.cuda.set_device(rank);props=torch.cuda.get_device_properties(rank)
    require(str(props.uuid).removeprefix('GPU-').lower()==plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower(),'Actual physical rank')
    cap=(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
    torch.cuda.set_per_process_memory_fraction(cap/props.total_memory,rank)
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as norms
    source=Path(plan['selected_worker_snapshot']).read_text()
    require(hashlib.sha256(source.encode()).hexdigest()==plan['selected_worker_sha256'],'Exact original selected numerical worker')
    flags=lambda:(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    initial_flags=flags();previous_argv=sys.argv;stats=None;context=None;completed=False
    methods=(native._cpu_input_layout,native._native_prepared,native.cache_readout,
        native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache,native.enable_native_marlin_cpu_input_layout_cache)
    namespace={'__name__':'__main__','__file__':str(ROOT/'benchmarks/training_perf/sft.py')}
    original_enable=native.enable_native_marlin_cpu_input_layout_cache
    if args.mode=='retain':
        mapped.require_hot_operation(plan);mapped.require_layout_data_gate(plan)
        def enable():
            nonlocal context,stats
            require(context is None,'One original model cache factory')
            original_enable();context,quality_context=mapped_context(native,norms,plan)
            stats,clear=context.__enter__()
            namespace.update(_packed_update_clear=clear,_quality_native_cache_context=quality_context)
        native.enable_native_marlin_cpu_input_layout_cache=enable
    sys.argv=[namespace['__file__'],*[x.replace('{output}',str(args.output.resolve())) for x in argv]]
    try:
        # Control executes the exact original source with no numerical/cache fork.
        executed=source if args.mode=='control' else instrument_source(source)
        exec(compile(executed,namespace['__file__'],'exec'),namespace)
        completed=True
    finally:
        if context is not None:context.__exit__(*sys.exc_info())
        native.enable_native_marlin_cpu_input_layout_cache=original_enable
        sys.argv=previous_argv
        restored=methods==(native._cpu_input_layout,native._native_prepared,native.cache_readout,
            native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache,native.enable_native_marlin_cpu_input_layout_cache)
        require(restored,'Exact original native methods restored')
        write(args.output/f'packed-retention-rank{rank}.json',dict(mode=args.mode,endpoint_updates=n,
            rank=rank,completed=completed,plan_sha256=sha(args.plan),entry_sha256=sha(__file__),
            executed_SFT_source_sha256=hashlib.sha256(executed.encode()).hexdigest(),
            original_selected_control_source_exact=args.mode=='control',original_native_methods_restored=restored,
            stats=stats,original_native_final_cache=native.cache_readout(),queue_ancestor_lease_witness=leases,
            source_sha256=plan['source_sha256'],initial_flags=initial_flags,final_flags=flags(),
            actual_UUID=str(props.uuid),allocator_cap_bytes=cap,peak_allocated_bytes=torch.cuda.max_memory_allocated(rank),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(rank),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            Torch_threads=torch.get_num_threads(),fresh_initial_and_final_NLL=True,
            complete_child_board_energy=board.interval(whole_start,board.snapshot()),
            board_interval_scope='Actual rank before-framework to after original export/cleanup; per-rank endpoints differ; excludes torchrun and CPU/RAM/PSU; not queue-whole-worker energy',
            whole_model_quality_qualified=False,automatic_promotion=False))
        signal.alarm(0)


if __name__=='__main__':main()

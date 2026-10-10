"""Default-off native lease/controller continuation for capture V2, one arm/job."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import signal

HERE=Path(__file__).resolve().parent
ENTRY=Path(__file__).resolve()
PREFIX='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def definition(source,name):
    return ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name))

def exact_change(source,changes):
    changed=source
    for before,after in changes:
        if changed.count(before)!=1 or after in changed:raise ValueError('Exact numerical controller seam: '+before)
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    if inverse!=source:raise ValueError('Whole original controller inverse')
    return changed

def verify_captures(active,plan,arm,base):
    batch=plan['original_corpus']['batches'][0]
    names=None;total=0
    for rank in range(6):
        meta=active/f'rank{rank}.pre-reduction.json'
        base.worker.require(not meta.is_symlink() and meta.stat().st_size<=2*2**20,'Bounded native capture metadata before read')
        record=base.worker.read(meta)
        base.worker.require(record['schema']=='sft31_original_local_pre_reduction_capture_v1'
            and record['arm']==arm and record['rank']==rank and record['actual_productive_updates']==1
            and record['original_corpus_batch']==batch and record['parameter_count']==220
            and len(record['parameter_names'])==len(set(record['parameter_names']))==220
            and len(record['tensors'])==220 and not record['productive_CPU_staging']
            and record['clones_retained_through_quiescence_and_successful_export']
            and record['export_after_original_Adam_and_final_sync']
            and all(record[key] is False for key in ('finite_qualified','numerical_qualified','performance_qualified',
                'pilot_quality_qualified','training_quality_qualified'))
            and record['reduction_error_envelope'] is None and record['paired_comparison'] is None,
            'Capture-only220 native local tensors and original one-Adam lifetime')
        if names is None:names=record['parameter_names']
        base.worker.require(record['parameter_names']==names,'All-rank exact ordered tensor names')
        expected=(base.worker._placement.witness(base.worker._placement.prior.load_policy(),0,rank)
            if arm=='candidate' else batch['per_rank'][rank])
        base.worker.require(record['original_example']==expected and record['marker'][:3]==[1,0,batch['sha256']]
            and len(record['marker'][3])==64 and record['marker'][4]==batch['global_target_tokens'],
            'Actual original example/global batch/initial shard/objective join')
        ref=record['payload'];path=active/f'rank{rank}.pre-reduction.safetensors'
        base.worker.require(ref['path']==str(path) and not path.is_symlink() and path.is_file()
            and path.stat().st_size==ref['bytes']<=128*2**20 and isinstance(ref['sha256'],str)
            and len(ref['sha256'])==64 and record['captured_tensor_bytes']+65536<=128*2**20,
            'Exact producer-hashed payload/stat bound; no second payload read')
        groups=record['groups']
        base.worker.require(groups and all(group['rank_order']==list(range(6)) and group['all_reduce_group'] is None
            and group['all_reduce_grads'] and group['partial_reduce_output_absent']
            and group['source_sha256']=='47a1eb2da6636cec4a59d5ca4edf3fa4c60f2b974e3be0d2474e05895e1ebc6c'
            and group['caller_source_sha256']=='352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d'
            and group['capture_stage']=='incoming unsharded_grads before native reshuffle/copy/cast/clear/predivide'
            for group in groups),'Native group/dtype/factor/source descriptors retained')
        base.worker.require(all(set(('backend','orig_dtype','incoming_dtypes','reduce_dtype',
            'gradient_divide_factor','force_sum_reduction_for_comms','predivide_factor','postdivide_factor',
            'reduce_scatter_op','all_reduce_op','torch_version','CUDA_build_version','NCCL_version'))<=set(group)
            and group['index']==index for index,group in enumerate(groups)),
            'Every actual native precision/division/operation/runtime descriptor is present')
        base.worker.require(sum(row['bytes'] for row in record['tensors'])==record['captured_tensor_bytes']
            and all(row['group_index'] in range(len(groups)) and row['shape']==row['clone_shape']
                and len(row['stride'])==len(row['clone_stride'])==len(row['shape'])
                and row['source_data_ptr']!=row['clone_data_ptr']
                and set(('dtype','device','source_storage_offset','source_version','clone_storage_offset',
                    'shard_dim','native_padded_copy_shape','native_reduce_input_element_offset',
                    'native_reduce_output_element_offset','native_padded_input_numel','sharded_size',
                    'sharded_stride'))<=set(row) for row in record['tensors'])
            and all([row['dtype'] for row in record['tensors'] if row['group_index']==index]==group['incoming_dtypes']
                for index,group in enumerate(groups)),
            'Tensor storage/shape/dtype/native layout and byte joins match actual producer descriptors')
        base.worker.require([row['name'] for row in record['tensors']]==record['parameter_names']
            or set(row['name'] for row in record['tensors'])==set(record['parameter_names']),
            'Native capture traversal is joined by unique parameter names')
        total+=ref['bytes']
    base.worker.write(active/'all-rank-local-gradient-capture-closure.json',dict(passed=True,
        arm=arm,actual_productive_updates=1,parameter_count_per_rank=220,payload_bytes=total,
        native_producer_payload_SHA_retained=True,independent_payload_SHA=False,
        array_comparison=False,numerical_qualified=False,finite_qualified=False,
        pilot_quality_qualified=False,performance_qualified=False,fit_qualified=False))

def compose(arm,plan,earned,base,worker):
    raw=base._source if hasattr(base,'_source') else base.source
    verifier=definition(raw,'verify_combined')
    verifier=exact_change(verifier,(("n == 6 if plan['sustained_runtime']['mode'] == 'integration'",
        "n == 1 if plan['sustained_runtime']['mode'] == 'integration'"),))
    namespace={**vars(base),'worker':base.worker}
    seams={}
    if arm=='candidate':
        selected=definition(base.accounting_source,'selected_lengths')
        selected=exact_change(selected,(("len(report['rows'])==7","len(report['rows'])==2"),))
        cache=definition(base._cache._v3_source,'verify_cache')
        cache=exact_change(cache,(("n==6 and plan['expected_cache_counts']==worker.cache_counts(n)",
            "n==1 and plan['expected_cache_counts']==worker.cache_counts(6) and plan['numerical_capture']['contract']['productive_updates']==1"),))
        exec(compile(selected+'\n'+cache,str(ENTRY)+':native_selected_lengths_cache_endpoint_inverse','exec'),namespace)
        seams.update(selected_lengths=selected,verify_cache=cache)
    exec(compile(verifier,str(ENTRY)+':native_complete_one_Adam_verifier','exec'),namespace)
    native_verify=namespace['verify_combined']
    def verify(active,current):
        native_verify(active,current)
        result=base.worker.read(active/'result.json')
        base.worker.require(result['numerical_capture_only'] is True and result['capture_timing_excluded_from_performance'] is True
            and result['measured_loop']['profiling_diagnostic'] is True
            and result['measured_loop']['throughput_comparable'] is False,'Instrumented capture timing never promoted')
        verify_captures(active,current,arm,base)
    source=base.controller_source(earned)
    old_worker=Path(base.worker.ENTRY).name
    before="and not (active/'quality.json').exists() and (active/'adapters.full.safetensors').exists()"
    after="and not (active/'quality.json').exists() and all((active/f'rank{i}.pre-reduction.json').exists() and (active/f'rank{i}.pre-reduction.safetensors').exists() for i in range(6))"
    source=exact_change(source,((old_worker,worker.ENTRY.name),(before,after),
        ('P2P_FUSED_PACK_COMBINED_CONTINUOUS_COMPLETED_ALL_QUALIFICATION_HELD','NUMERICAL_LOCAL_GRADIENT_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'),
        ("'performance_promotion':False", "'performance_promotion':False,'numerical_capture_only':True,'capture_timing_excluded_from_performance':True")))
    # Reuse the original global helper dictionary; evaluate only its pure construction.
    run_node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    scope_node=next(n for n in run_node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='scope' for t in n.targets))
    scope=eval(compile(ast.Expression(scope_node.value),str(ENTRY)+':native_scope_constructor','eval'),vars(base))
    scope.update(__file__=str(ENTRY),PREP=worker.PREP,AP=worker.APS[arm],
        admission=lambda path:worker.admission(path)[1],verify_combined=verify)
    exec(compile(source,str(ENTRY)+':whole_native_controller_capture_inverse','exec'),scope)
    return scope['controller'],dict(controller=source,verifier=verifier,**seams)

def run(plan_path,output):
    worker=load(HERE/(PREFIX+'worker-v1.py'),'root_exact_numerical_capture_binding')
    prep=worker.metadata(worker.PREP)
    arm,plan,earned,_=worker.admission(plan_path,prep)
    ref=prep['arms'][arm]['controller']
    worker.require(worker.sha(ref['path'])==ref['sha256'] and Path(ref['path']).stat().st_size==ref['bytes'],
        'Exact unchanged native controller provider')
    base=load(ref['path'],'numerical_private_native_controller_'+arm)
    controller,_=compose(arm,plan,earned,base,worker)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded numerical one-Adam controller')))
    signal.alarm(plan['budget']['controller_seconds'])
    try:controller(output)
    finally:signal.alarm(0)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_calls":0}');return
    worker=load(HERE/(PREFIX+'worker-v1.py'),'numerical_controller_entry_binding')
    worker.require(args.plan in worker.APS.values() and args.output and args.output.is_absolute(),
        'Exact canonical numerical controller entry before providers')
    run(args.plan,args.output)

if __name__=='__main__':main()

"""Default-off metadata alignment only. Never opens gradient payloads."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import stat

HERE=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-numerical-pair-readout-prep-resume-20261011-'
ENTRY=Path(__file__).resolve()
PREP=HERE/(PREFIX+'preparation-v1.json')
LIMIT=32*2**20
SINGLE=2*2**20
QUALIFICATION=dict(finite=False,numerical=False,pilot_quality=False,training_quality=False,performance=False,fit=False,gain=False)
STAGE='incoming unsharded_grads before native reshuffle/copy/cast/clear/predivide'
COLLECTIVES_SHA='47a1eb2da6636cec4a59d5ca4edf3fa4c60f2b974e3be0d2474e05895e1ebc6c'
PARAM_GROUP_SHA='352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d'

def require(ok,message):
    if not ok:raise ValueError(message)

def hexsha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

class Metadata:
    def __init__(self):self.bytes=0;self.cache={}
    def read(self,ref):
        require(set(ref)=={'path','bytes','sha256'} and type(ref['bytes']) is int and 0<ref['bytes']<=SINGLE and hexsha(ref['sha256']),'Bounded exact metadata ref before read')
        path=Path(ref['path'])
        require(path.is_absolute() and path.suffix=='.json' and path.resolve()==path and not path.is_symlink(),'Canonical JSON metadata only; no payload reads')
        before=path.stat();identity=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
        require(stat.S_ISREG(before.st_mode) and before.st_size==ref['bytes'],'Pinned regular metadata stat before read')
        if str(path) in self.cache:
            digest,seen,value=self.cache[str(path)];require(seen==identity and digest==ref['sha256'],'Stable metadata cached identity');return value
        require(self.bytes+before.st_size<=LIMIT,'Aggregate metadata budget before read')
        with path.open('rb') as handle:
            fd=os.fstat(handle.fileno());require((fd.st_dev,fd.st_ino,fd.st_size,fd.st_mtime_ns)==identity,'Metadata FD/path identity')
            raw=handle.read(before.st_size+1);end=os.fstat(handle.fileno())
        after=path.stat();require(len(raw)==before.st_size and (end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns)==identity and (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)==identity,'Unchanged metadata content lifetime')
        self.bytes+=len(raw);digest=hashlib.sha256(raw).hexdigest();require(digest==ref['sha256'],'Actual metadata SHA')
        value=json.loads(raw);self.cache[str(path)]=(digest,identity,value);return value

def selected(policy,batch,rank):
    original=policy['batches'][batch]['order_by_rank'][rank];example=policy['batches'][batch]['examples'][original]
    return dict(policy_sha256='c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31',numerical_cohort='large_SFT_fixed_hardware_aware_rank_placement_v1',batch_index=batch,rank=rank,original_example_index=original,unchanged_global_batch_sha256=policy['batches'][batch]['unchanged_global_batch_sha256'],**{k:example[k] for k in ('instance_id','input_tokens','target_tokens','loss_start','input_ids_sha256','supervised_positions_sha256','unchanged_example_sha256')})

def check_record(record,arm,rank,contract,active):
    batch=contract['original_corpus']['batches'][0]
    require(record['schema']=='sft31_original_local_pre_reduction_capture_v1' and record['arm']==arm and record['rank']==rank and record['actual_productive_updates']==1,'Exact original one-Adam capture identity')
    expected=batch['per_rank'][rank] if arm=='control' else selected(contract['policy'],0,rank)
    require(record['original_example']==expected and record['original_corpus_batch']==batch and record['marker'][:3]==[1,0,batch['sha256']] and hexsha(record['marker'][3]) and record['marker'][4]==batch['global_target_tokens'],'Original example/unchanged globalbatch/initial physical-rank shard/normalization')
    names=record['parameter_names'];rows=record['tensors'];groups=record['groups']
    require(record['parameter_count']==220 and len(names)==len(set(names))==len(rows)==220 and all('lora_' in n for n in names) and len({r['name'] for r in rows})==220 and set(r['name'] for r in rows)==set(names),'Exactly220 uniquely named original incoming LoRA gradients')
    require(record['clones_retained_through_quiescence_and_successful_export'] is True and record['productive_CPU_staging'] is False and record['export_after_original_Adam_and_final_sync'] is True and all(record[k] is False for k in ('finite_qualified','numerical_qualified','performance_qualified','pilot_quality_qualified','training_quality_qualified')) and record['reduction_error_envelope'] is None and record['paired_comparison'] is None,'Original capture lifetime/qualification holds')
    payload=record['payload'];require(set(payload)=={'path','bytes','sha256'} and payload['path']==str(Path(active)/f'rank{rank}.pre-reduction.safetensors') and type(payload['bytes']) is int and 0<payload['bytes']<=128*2**20 and hexsha(payload['sha256']),'Exact producer payload ref only; no independent payload read/hash')
    require(type(record['captured_tensor_bytes']) is int and record['captured_tensor_bytes']+65536<=128*2**20 and sum(r['bytes'] for r in rows)==record['captured_tensor_bytes'],'Native captured tensor byte accounting')
    require(groups and [g['index'] for g in groups]==list(range(len(groups))),'Native ordered communication groups')
    for group in groups:
        required=('backend','orig_dtype','incoming_dtypes','reduce_dtype','gradient_divide_factor','force_sum_reduction_for_comms','predivide_factor','postdivide_factor','reduce_scatter_op','all_reduce_op','torch_version','CUDA_build_version','NCCL_version')
        require(all(k in group for k in required) and group['rank_order']==list(range(6)) and group['all_reduce_group'] is None and group['all_reduce_grads'] is True and group['partial_reduce_output_absent'] is True and group['source_sha256']==COLLECTIVES_SHA and group['caller_source_sha256']==PARAM_GROUP_SHA and group['capture_stage']==STAGE,'Actual native dtype/factors/operation/rank-order/version source descriptors')
        require(group['backend'] and group['reduce_dtype'] and group['torch_version'] and group['CUDA_build_version'] and type(group['force_sum_reduction_for_comms']) is bool,'Concrete runtime reduction identity')
        for k in ('gradient_divide_factor','predivide_factor','postdivide_factor'):
            require(group[k] is None or (type(group[k]) in (float,int) and math.isfinite(group[k]) and group[k]>0),'Native division factors are positive finite or absent')
        local=[r for r in rows if r['group_index']==group['index']]
        require(local and [r['dtype'] for r in local]==group['incoming_dtypes'],'Native group dtype and traversal join')
        offset=0
        for row in local:
            shape=row['shape'];dim=row['shard_dim'];require(shape and all(type(n) is int and n>0 for n in shape) and type(dim) is int and 0<=dim<len(shape),'Native gradient shape/shard dimension')
            padded=list(shape)
            if dim!=0:require(shape[dim]%6==0,'Native non-dim0 even reshuffle');padded[0]*=6;padded[dim]//=6
            padded[0]=(padded[0]+5)//6*6;numel=math.prod(padded)
            size={'torch.bfloat16':2,'torch.float16':2,'torch.float32':4}.get(row['dtype'])
            require(size is not None and row['bytes']==math.prod(shape)*size and row['clone_shape']==shape and len(row['stride'])==len(row['clone_stride'])==len(shape) and row['device']=='cuda:'+str(rank) and row['source_data_ptr']!=row['clone_data_ptr'],'Represented clone shape/dtype/device/isolated storage bytes')
            require(row['native_padded_copy_shape']==padded and row['native_padded_input_numel']==numel and row['native_reduce_input_element_offset']==offset and row['native_reduce_output_element_offset']==offset//6,'Exact native padded group layout/offsets')
            require(all(k in row for k in ('source_storage_offset','source_version','clone_storage_offset','sharded_size','sharded_stride')),'Native source/lifetime/sharded descriptors present')
            offset+=numel
    require(all(type(row['group_index']) is int and 0<=row['group_index']<len(groups) for row in rows),'All220 group joins')
    return {row['name']:row for row in rows}

def align(records,contract,actives):
    require(set(records)==set(actives)=={'control','candidate'} and all(len(records[a])==6 for a in records),'Both six-rank arms before alignment')
    batch=contract['original_corpus']['batches'][0];order=contract['policy']['batches'][0]['order_by_rank']
    require(sorted(order)==list(range(6)) and contract['policy']['batches'][0]['unchanged_global_batch_sha256']==batch['sha256'],'Fixed whole-example permutation')
    maps={a:[] for a in records};names=None
    for arm in ('control','candidate'):
        for rank,record in enumerate(records[arm]):
            maps[arm].append(check_record(record,arm,rank,contract,actives[arm]))
            if names is None:names=record['parameter_names']
            require(record['parameter_names']==names,'Exact ordered named parameter identity all12 ranks')
    require(all(records['control'][r]['marker'][3]==records['candidate'][r]['marker'][3] for r in range(6)),'Common initial adapter shard digests compared at same physical rank before example remap')
    joins=[]
    for original_rank in range(6):
        candidate_rank=order.index(original_rank);c=records['control'][original_rank];d=records['candidate'][candidate_rank]
        require(d['original_example']['instance_id']==c['original_example']['instance_id'] and d['original_example']['input_tokens']==c['original_example']['input_tokens'] and d['original_example']['target_tokens']==c['original_example']['target_tokens'],'Example identity/counts, never same-rank gradient pairing')
        for name in names:
            x,y=maps['control'][original_rank][name],maps['candidate'][candidate_rank][name]
            require(x['shape']==y['shape'] and x['dtype']==y['dtype'],'Same named represented gradient shape/dtype across example')
            gx=c['groups'][x['group_index']];gy=d['groups'][y['group_index']]
            require({k:gx[k] for k in gx if k!='incoming_dtypes'}=={k:gy[k] for k in gy if k!='incoming_dtypes'},'Exact native reduction descriptors across aligned example')
        joins.append(dict(original_example_index=original_rank,instance_id=c['original_example']['instance_id'],control_rank=original_rank,candidate_rank=candidate_rank,parameter_count=220))
    return dict(schema='sft31_original_local_gradient_pair_metadata_alignment_v1',passed=True,metadata_alignment_passed=True,arrays_inspected=False,payload_bytes_read=0,independent_payload_SHA=False,example_joins=joins,ordered_parameter_names=names,paired_gradient_count=1320,producer_payload_refs={a:[r['payload'] for r in records[a]] for a in records},capture_stage=STAGE,numerical_policy=contract['numerical_policy'],qualification=QUALIFICATION,holds=contract['numerical_policy']['holds'])

def admit(permit,prep,meta):
    require(permit['schema']=='sft31_original_local_gradient_pair_metadata_permit_v1' and permit['metadata_only'] is True and permit['tensor_read_authorized'] is False,'Metadata-only root authority; no array grant inferred')
    require(permit['reader']['path']==str(ENTRY) and permit['reader']['sha256']==hashlib.sha256(ENTRY.read_bytes()).hexdigest() and permit['preparation']['path']==str(PREP),'Exact reviewed reader/preparation identities')
    cost=meta.read(permit['cost']);review=meta.read(permit['independent_review'])
    require(cost['approved'] is True and cost['metadata_only'] is True and cost['limits']==prep['actual_metadata_limits'] and review['source_review_passed'] is True and review['blockers']==[] and review['reader_sha256']==permit['reader']['sha256'],'Separate cost and independent metadata reader review before captures')
    release=meta.read(permit['released_leases'])
    require(release['schema']=='sft31_numerical_capture_pair_released_leases_v1' and release['passed'] is True and release['GPUs']==list(range(6)) and release['GPU_UUIDs']==prep['contract']['GPU_UUIDs'] and release['leases_released'] is True and release['no_running_or_pending_GPU_jobs'] is True,'Root retained full-six queue/lease closure; no live sensing')
    records={};actives={}
    for arm in ('control','candidate'):
        refs=permit['arms'][arm];ap=meta.read(refs['AP']);mf=meta.read(refs['MF']);receipt=meta.read(refs['C0']);admission=meta.read(refs['actual_source_admission']);closure=meta.read(refs['capture_closure'])
        require(ap['schema']=='sft31_root_admitted_numerical_capture_v1' and ap['job_label']==prep['jobs'][arm] and ap['numerical_capture']['contract']==prep['capture_contract'] and all(ap[k]==v for k,v in prep['common_AP_fields'].items()),'Actual source-bound capture AP preserves checkpoint/corpus/initializer/objective/Adam')
        require(admission['schema']=='sft31_root_numerical_capture_actual_admission_v1' and admission['passed'] is True and admission['arm']==arm and admission['AP']==refs['AP'] and admission['MF']==refs['MF'] and admission['qualification']==QUALIFICATION,'Actual immutable arm source admission before metadata')
        require(mf['label']==ap['job_label'] and mf['gpus']==list(range(6)) and mf['environment']=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'} and mf['diagnostic_timing'] is True,'Same actual controlled diagnostic and workspace')
        job=Path(refs['C0']['path']).parent;active=job/'worker/candidate';actives[arm]=str(active)
        require(job.name==ap['job_label'] and str(job)==prep['queue_jobs_root']+'/'+ap['job_label'] and refs['capture_closure']['path']==str(active/'all-rank-local-gradient-capture-closure.json'),'Canonical job/worker capture path')
        command=[a.replace('{output}',str(job/'worker')) for a in mf['command']]
        require(receipt['label']==ap['job_label'] and receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['gpus']==list(range(6)) and receipt['command']==command and 'resource_violation' not in receipt,'Successful C0 only; no recovery exemption')
        require(closure['passed'] is True and closure['arm']==arm and closure['actual_productive_updates']==1 and closure['parameter_count_per_rank']==220 and closure['native_producer_payload_SHA_retained'] is True and closure['independent_payload_SHA'] is False and closure['array_comparison'] is False and all(closure[k] is False for k in ('numerical_qualified','finite_qualified','pilot_quality_qualified','performance_qualified','fit_qualified')),'All-rank producer-only capture closure, no numerical promotion')
        require(len(refs['capture_metadata'])==6 and all(ref['path']==str(active/f'rank{r}.pre-reduction.json') for r,ref in enumerate(refs['capture_metadata'])),'Exact12 rank metadata refs before read')
        records[arm]=[meta.read(ref) for ref in refs['capture_metadata']]
        require(sum(row['payload']['bytes'] for row in records[arm])==closure['payload_bytes']<=2**30,'All payload producer byte refs close bounded arm')
    return align(records,prep['contract'],actives)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--permit',type=Path);p.add_argument('--permit-sha256');p.add_argument('--output',type=Path);args=p.parse_args()
    if not args.run:print('{"default_off":true,"metadata_only":true,"tensor_reads":0}');return
    require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(n)=='1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Root CPU46/math1/empty CUDA metadata-only cost')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s metadata cap')));signal.alarm(120)
    require(args.permit and args.permit.is_absolute() and hexsha(args.permit_sha256) and args.output and args.output.is_absolute() and args.output.resolve()==args.output and not args.output.exists(),'Explicit pinned root permit and create-only canonical output')
    meta=Metadata();st=args.permit.stat();permit=meta.read(dict(path=str(args.permit),bytes=st.st_size,sha256=args.permit_sha256));prep=meta.read(permit['preparation'])
    result=admit(permit,prep,meta);result['metadata_bytes_read']=meta.bytes;raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();require(len(raw)<=SINGLE,'2MiB compact metadata alignment report')
    with args.output.open('xb') as handle:handle.write(raw)
    signal.alarm(0)
    print(json.dumps({'metadata_alignment_passed':True,'arrays_inspected':False,'qualification':QUALIFICATION}))
if __name__=='__main__':main()

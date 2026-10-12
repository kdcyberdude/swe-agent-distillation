"""CPU-only closed-receipt reader; never starts an actor or reads running output."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timedelta,timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
ACTOR='RESUMHEADPP1HEAD14C'
JOB='baseline32k-large-vllm-native-M2-head-gap-v3'


def require(ok,message):
    if not ok:raise ValueError(message)


def ref(path):
    path=Path(path).resolve();raw=path.read_bytes()
    require(0<len(raw)<=2**21,'Compact retained evidence only')
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    value=ref(path)
    return json.loads(Path(value['path']).read_bytes()),value


def distribution(values):
    if not values:return None
    require(all(math.isfinite(v) and v>=0 for v in values),'Finite nonnegative timing')
    return dict(count=len(values),sum_ms=sum(values),mean_ms=statistics.mean(values),
        median_ms=statistics.median(values),minimum_ms=min(values),maximum_ms=max(values))


def disjoint_wall(row):
    """Assign each measured wall segment to its innermost inclusive interval.

    This only partitions the union of observer wall timers, never the stream gap.
    """
    intervals=row.get('cpu_intervals',[])
    for interval in intervals:
        require(interval['succeeded'] is True and 0<=interval['begin_ms']<=interval['end_ms'],
            'Successful ordered measured CPU wall scope')
    points=sorted({r[k] for r in intervals for k in ('begin_ms','end_ms')})
    exclusive=Counter();union=0.
    for begin,end in zip(points,points[1:]):
        midpoint=(begin+end)/2
        active=[r for r in intervals if r['begin_ms']<=midpoint<r['end_ms']]
        if not active:continue
        innermost=min(active,key=lambda r:r['end_ms']-r['begin_ms'])
        exclusive[innermost['label']]+=end-begin;union+=end-begin
    require(abs(sum(exclusive.values())-union)<1e-6,'Disjoint observed wall union')
    return dict(exclusive),union


def phase_summary(profile):
    rows=profile['rows'];require(0<len(rows)<=64,'Bounded retained dispatch rows')
    for row in rows:require(math.isfinite(row['cuda_ms']) and row['cuda_ms']>=0,'Closed forward event')
    phases={key:distribution([r['cuda_stages'][key] for r in rows if key in r.get('cuda_stages',{})])
        for key in ('vocabulary_head','actual_native_sampler')}
    inclusive=defaultdict(list);exclusive=defaultdict(list);unions=[];counts=Counter();byte_scopes=defaultdict(Counter)
    for row in rows:
        for interval in row.get('cpu_intervals',[]):
            label=interval['label'];inclusive[label].append(interval['end_ms']-interval['begin_ms']);counts[label]+=1
            if interval.get('input_bytes') is not None:byte_scopes[label]['known_input_bytes']+=interval['input_bytes']
            if interval.get('result_bytes') is not None:byte_scopes[label]['known_result_bytes']+=interval['result_bytes']
        disjoint,union=disjoint_wall(row);unions.append(union)
        for label,value in disjoint.items():exclusive[label].append(value)
    exclusive_total={key:distribution(values) for key,values in exclusive.items()}
    total_union=sum(unions)
    return dict(sampled_batches=len(rows),sampled_actual_rows=sum(row['rows'] for row in rows),
        batch_rows_histogram=dict(Counter(str(row['rows']) for row in rows)),
        graph_modes=dict(Counter(row['graph_mode'] for row in rows)),
        forward_cuda_ms=distribution([r['cuda_ms'] for r in rows]),stage_cuda_ms=phases,
        stream_gap_ms=distribution(profile.get('cuda_stream_gaps_ms',[])),
        inclusive_nested_wall_ms={key:distribution(values) for key,values in inclusive.items()},
        nonoverlap_measured_wall_exclusive_ms=exclusive_total,
        nonoverlap_measured_wall_union_ms=distribution(unions),
        share_of_only_instrumented_wall_union={key:values['sum_ms']/total_union for key,values in exclusive_total.items()} if total_union else {},
        measured_bytes={key:dict(values) for key,values in byte_scopes.items()},
        CPU_wall_scope='Innermost interval assignment partitions only measured observer wall union. Wall includes existing GPU work/waits/copies. Nested inclusive timers are never summed.',
        CUDA_scope='Current native stream spans and dependencies already joined; GPU-idle time and other-stream kernels are not measured.',
        CPU_and_CUDA_axes_different_no_subtraction=True,stream_gap_partition_established=False,
        first4_measured_decode_batches_are_warmup_diagnostics=True,
        steady_forward_cuda_ms=distribution([r['cuda_ms'] for r in rows[4:]]),
        steady_stage_cuda_ms={key:distribution([r['cuda_stages'][key] for r in rows[4:] if key in r.get('cuda_stages',{})])
            for key in ('vocabulary_head','actual_native_sampler')})


def actual_sampling(actor,closure,screen,profile):
    metadata=closure['native_metadata_closure'];requests=metadata['requests']
    require(len(requests)==2 and metadata['native_render_request_seed_token_density_finished'] is True,
        'Closed original pair native density/finish join')
    manifest=json.loads((actor/'manifest.json').read_bytes());manifest_sha=ref(actor/'manifest.json')['sha256']
    workers={};currents={};raws={};digest_rows=[]
    for prefix,target in [('worker',workers),('current-head-worker',currents),('current-head-raw',raws)]:
        for path in sorted((actor/'capture').glob(prefix+'-*.json')):
            row,evidence=load(path);key=(row['native_request_id'],row['position'])
            require(key not in target,'Unique per-action original witness')
            target[key]=(row,evidence);digest_rows.append(evidence)
    outcomes=[];steps=defaultdict(list);q_current_diffs=[];raw_bytes=set();all_q=[]
    for request in sorted(requests,key=lambda row:row['index']):
        binding=request['native_token_density_binding'];native=binding['native_request_id'];tokens=binding['generated_token_ids']
        q=binding['sampling_logprobs'];require(len(tokens)==len(q)==binding['sampled_token_count'],'Every actual action has q')
        token_digest=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()
        for position,(token,score) in enumerate(zip(tokens,q,strict=True)):
            key=(native,position);worker,worker_ref=workers[key];current,current_ref=currents[key];raw,raw_ref=raws[key]
            require(worker['sampled_token_id']==current['selected_token_id']==raw['selected_token_id']==token
                and worker['sampling_logprob']==worker['raw_model_logprob']==score
                and worker['native_M2_seed']==request['seed'] and worker['prompt_token_count']==2626,
                'Actual selected action/raw-q/seed/prompt correspondence')
            require(current['raw_current_receipt_sha256']==raw_ref['sha256']
                and current['raw_logits_bytes_unchanged'] is True and raw['raw_logits_bytes_unchanged'] is True
                and current['raw_logits_sha256_before']==current['raw_logits_sha256_after']
                and raw['raw_logits_sha256_before']==raw['raw_logits_sha256_after']
                and current['actor_manifest_sha256']==raw['actor_manifest_sha256']==manifest_sha
                and current['policy_version']==raw['policy_version']=='base',
                'Independent current full-row hash/raw/committed/epoch witnesses preserved')
            require(math.isfinite(score) and score<=0 and math.isfinite(current['current_native_logprob'])
                and current['current_native_logprob']<=0,'Finite actual q/current score')
            all_q.append(score);q_current_diffs.append(abs(score-current['current_native_logprob']))
            raw_bytes.add((tuple(current['raw_logits_shape']),current['raw_logits_dtype']))
            steps[worker['native_M2_sampler_step']].append(worker)
        outcomes.append(dict(index=request['index'],seed=request['seed'],actual_output_tokens=len(tokens),
            natural_prompt_tokens=2626,actual_combined_tokens=2626+len(tokens),generated_token_ids_sha256=token_digest,
            native_request_id=native,sampling_logprobs_sha256=hashlib.sha256(json.dumps(q,separators=(',',':')).encode()).hexdigest(),
            native_finish_reason=binding['finish_reason'],HTTP_finish_reason=binding['http_finish_reason'],
            stop_reason=binding['stop_reason']))
    total=sum(row['actual_output_tokens'] for row in outcomes)
    require(len(workers)==len(currents)==len(raws)==total,'All three durable action receipts exist')
    for step,values in steps.items():
        require(len(values) in (1,2) and all(row['native_batch_rows']==len(values) for row in values),'Actual committed batch occupancy')
    return dict(requests=outcomes,total_actual_output_tokens=total,actual_sampler_steps=len(steps),
        whole_pair_sampler_batch_occupancy=dict(Counter(str(len(values)) for values in steps.values())),
        actual_q_finite_and_native_raw_equal=True,original_neutral_seed_and_actual_token_join=True,
        independent_current_witnesses=len(currents),durable_action_receipts=3*total,
        current_vs_sampler_absolute_logprob_difference={key.removesuffix('_ms'):value for key,value in distribution(q_current_diffs).items()},
        current_vs_sampler_difference_scope='FP32 independent full-head density vs ordinary native sampling q on actual selected tokens; numerical diagnostic, not learner or training quality qualification',
        raw_head_rows=[dict(shape=list(shape),dtype=dtype) for shape,dtype in sorted(raw_bytes)],
        receipt_refs_digest=hashlib.sha256(json.dumps(digest_rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        receipt_digest_count=len(digest_rows),policy_checkpoint=manifest['current_head_capture']['policy_checkpoint'])


def read_closed():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/JOB
    require((job/'receipt.json').is_file(),'CLOSED receipt required before accessing worker outputs')
    receipt,receipt_ref=load(job/'receipt.json')
    require(receipt['label']==JOB and 'exit_code' in receipt,'Exact closed job')
    actor=ROOT/'grpo_workstation_lab/experiments'/ACTOR
    if receipt['exit_code']!=0:
        return dict(schema='baseline32k_native_M2_head_gap_actual_readout_v3',status='CLOSED_FAILED',job=JOB,
            receipt=receipt_ref,exit_code=receipt['exit_code'],wall_seconds=receipt['wall_seconds'],
            profile_available=(actor/'native-M2/decode-profile.json').exists(),new_training_or_inference_runs=0,
            board_energy=None,useful_MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,
            numerical_qualified=False,pilot_training_quality_qualified=False,broader_quality_qualified=False,
            speedup_qualified=False,hardware_limit_proven=False)
    parent,parent_ref=load(actor/'startup-parent-result-v1.json')
    profile,profile_ref=load(actor/'native-M2/decode-profile.json')
    closure,closure_ref=load(actor/'native-M2/native-closure.json')
    screen,screen_ref=load(actor/'native-M2-first-two/result.json')
    require(parent['actual_GPU_UUID_owner_join_verified'] is True and parent['terminal_cleanup_verified'] is True
        and parent['lab_lease_reconciled'] is True,'Actual owner/source/terminal cleanup closure')
    require(profile['schema']=='baseline32k_native_M2_head_gap_events_v1' and profile['error'] is None
        and profile['restored_original_bound_method'] is True and profile['max_event_objects']==192
        and 0<profile['event_objects']<=192,'Closed exact bounded actual event observer')
    require(profile['source']['arithmetic_sampling_sync_copy_and_durable_ack_unchanged'] is True
        and len(profile['rows'])<=32 and profile['actual_decode_rows']<=64,'Exact observer source contract')
    require(all(set(row['cuda_stages'])=={'vocabulary_head','actual_native_sampler'} and row['cpu_intervals'] for row in profile['rows']), 'Actual nonempty phase coverage; missing is unknown, never zero')
    sampling=actual_sampling(actor,closure,screen,profile);phases=phase_summary(profile)
    elapsed=screen['host_cohort_makespan_seconds'];require(elapsed>0,'Actual whole-pair timing')
    time_finished=datetime.fromisoformat(receipt['finished_utc'])
    exclusive=phases['nonoverlap_measured_wall_exclusive_ms']
    dominant=max(exclusive,key=lambda key:exclusive[key]['sum_ms']) if exclusive else None
    return dict(schema='baseline32k_native_M2_head_gap_actual_readout_v3',status='CLOSED_DIAGNOSTIC_PASS',job=JOB,
        finished_utc=receipt['finished_utc'],finished_IST=time_finished.astimezone(timezone(timedelta(hours=5,minutes=30))).isoformat(),
        created_utc=datetime.now(timezone.utc).isoformat(),CPU_only_readout=True,new_training_or_inference_runs=0,
        measured_stream_sample=phases,actual_sampling=sampling,
        whole_request_measurement=dict(HTTP_pair_wall_seconds=elapsed,
            diagnostic_output_tokens_per_second=sampling['total_actual_output_tokens']/elapsed,
            parent_owned_lifecycle_seconds=parent['wall_seconds'],queue_lifecycle_seconds=receipt['wall_seconds'],
            scope='Original two requests including head/q/raw-hash/durable observer and HTTP completion; startup excluded from pair but included in parent/queue'),
        cleanup=dict(actual_GPU_UUID_owner_join_verified=True,terminal_cleanup_verified=True,lab_lease_reconciled=True),
        dominant_measured_wall_label=dominant,dominance_scope='Only measured nonoverlapping observer wall union; includes existing GPU work/waits and does not partition CUDA stream gaps.',
        comparison=dict(reference_closed_profile3=str(ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1BATCH12C/native-M2/decode-profile.json'),
            timing_cohort='New passive phase observer, fresh namespace; retain natural output trajectory and instrumentation differences',
            matched_speedup_qualified=False,do_not_infer_speedup_from_output_tok_per_second=True),
        workload=dict(model='gemma-4-31b-it-qat-w4a16-ct',weights='native W4/Marlin',activation='BF16',policy='base',TP=1,
            reserved_GPU_indices=list(range(6)),loaded_GPU_indices=[0],physical_GPU6_excluded=True,max_combined_tokens=32768,
            max_num_seqs=2,max_num_batched_tokens=1024,KV_bytes=4831838208,forced_padding_or_outputs=False),
        board_energy=None,useful_MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,GPU_idle_time=None,
        observer_overhead_qualified=False,numerical_qualified=False,pilot_training_quality_qualified=False,
        broader_quality_qualified=False,whole_GRPO_cycle_qualified=False,sustained600s_qualified=False,
        hardware_limit_proven=False,evidence=[receipt_ref,parent_ref,profile_ref,closure_ref,screen_ref])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read-closed',action='store_true')
    parser.add_argument('--schema-check-profile3',action='store_true');args=parser.parse_args()
    if args.schema_check_profile3:
        profile,_=load(ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1BATCH12C/native-M2/decode-profile.json')
        result=phase_summary(profile);print(json.dumps(dict(status='CPU_SCHEMA_PASS',sampled_batches=result['sampled_batches'],stage_cuda_ms=result['stage_cuda_ms'])))
    elif args.read_closed:
        result=read_closed();path=H/'baseline32k-vllm-head-gap-actual-readout-v3.json'
        with path.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps(dict(status=result['status'],readout=ref(path))))
    else:print('DEFAULT_OFF_CLOSED_RECEIPT_READER_NO_GPU_EXECUTION')

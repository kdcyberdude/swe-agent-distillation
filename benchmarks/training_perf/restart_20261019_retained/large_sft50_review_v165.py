"""Close the cache32 OOM from the retained local failure and allocator bytes."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-rows-cache32-model-20261020-v1'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
receipt=read(D/'receipt.json');summary=read(D/'worker/summary.json');rank=read(D/'worker/rank2.result.json')
assert receipt['exit_code']==1 and not receipt['timed_out'] and receipt['reason']=='completed'
assert not summary['passed'] and not rank['complete'] and rank['optimizer_steps']==1
assert rank['error'].startswith('OutOfMemoryError:') and '124.00 MiB' in rank['error']
assert rank['active_overlap_compute']==dict(repetition=2,kind='compute',task=['B',3,0,30],phase='B',document=3,start=30720,end=31744,input_slot=0,input_message=1167,output_slot=None)
for path in D.glob('worker/rank*.boot.json'):
    assert not Path('/proc',str(read(path)['pid'])).exists(),'Do not mutate a live worker snapshot'
snapshot=D/'worker/rank2.allocator_snapshot.json';assert ref(snapshot)['sha256']==rank['failure_allocator_snapshot']['sha256']
groups=defaultdict(Counter)
for segment in read(snapshot):
    key=segment['stream'],tuple(segment['segment_pool_id']),segment['segment_type'],segment['is_expandable'];row=groups[key]
    row['segments']+=1
    for name in ('total_size','allocated_size','active_size','requested_size'):row[name]+=segment[name]
    for block in segment['blocks']:
        row[block['state']]+=block['size']
        if block['state']=='inactive':row['largest_inactive_block_bytes']=max(row['largest_inactive_block_bytes'],block['size'])
compute=sum(row['inactive'] for key,row in groups.items() if key[0]==0)
other=sum(row['inactive'] for key,row in groups.items() if key[0]!=0)
assert compute==1588141568 and other==125304832
assert all(key[1]==(0,0) and key[3] for key in groups),'Snapshot has no private graph pool'
rows=rank['frozen_input_embedding_rows'];assert rows['selected_scaled_embedding_words_exact']==24358656
assert rows['original_parameter_object_released'] and rows['measured_requested_byte_decrease_after_CUDA_join']==2767757824
profile=read(A/'GPU2_kernel_profile_readout_v1.json');table=read(profile['GPU2_kernel_profile']['operator_table']['path'])
decode=next(row for row in table['operators'] if row['name']=='_decode');assert decode['calls']==11904
report=dict(schema='large_sft_first_principles_review_v165',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v164.json'),
    goal_status='active',current_goal_turn_classification='progress',
    failed_model=dict(receipt=ref(D/'receipt.json'),summary=ref(D/'worker/summary.json'),rank2=ref(D/'worker/rank2.result.json'),
        preflight=ref(A/'rows_cache32_preflight_v1.json'),watcher=ref(A/'rows_cache32_watcher_v1.json'),
        whole_queue_seconds=receipt['wall_seconds'],first_local_failure_rank=2,error=rank['error'],active_compute=rank['active_overlap_compute'],
        completed_rows=[{key:row[key] for key in ('repetition','warmup','step_seconds')} for row in rank['rows']],
        completed_optimizer_steps=1,partial_timing_excluded_from_promotion=True,other_rank_Gloo_errors_are_peer_failure_fallout=True,
        peak_trainer_RSS_bytes=summary['peak_trainer_rss_bytes'],peak_GPU_allocated_bytes=rank['peak_GPU_allocated_bytes'],
        peak_GPU_reserved_bytes=rank['peak_GPU_reserved_bytes'],peak_Torch_reserved_plus_external_bytes=rank['peak_Torch_reserved_plus_external_bytes'],
        input_row_release_and_all_scaled_words_verified_in_actual_model=True,freed_requested_GPU_bytes=2767757824,
        actual_model_memory_qualified=False,endpoint_comparison_complete=False,MFU_qualified=False,
        failed_energy_tail=ref(A/'rows_cache32_energy_tail_failure_v1.json')),
    allocator=dict(snapshot=ref(snapshot),compute_stream_inactive_bytes=compute,other_streams_inactive_bytes=other,
        pools=[dict(stream=key[0],pool_id=list(key[1]),segment_type=key[2],expandable=key[3],**row) for key,row in groups.items()],
        scope='Failure snapshot after exception unwinding; not an allocation history. Nearly all inactive bytes are on the compute stream. Exact OOM is inside persistent PDS allocation, repetition2/document3/backward packet30720:31744. All pools are ordinary expandable pools. Snapshot does not justify a copy-stream consolidation or prove which earlier allocations caused fragmentation.',
        allocator_already_expandable=True,caps_raised=False,unchanged_retry_admitted=False),
    primary_allocator_source='https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/c10/cuda/CUDACachingAllocator.cpp',
    next_decision=dict(candidate='Existing v4 Marlin backward-weight decoder, tested against current v3 before any model integration.',
        measured_current_decode_calls=decode['calls'],instrumented_decode_kernel_seconds=decode['self_device_us']/1e6,
        why='The actual current trace spends2.72s in11904 weight-decode launches. The existing64x128 decoder reads eight contiguous native Marlin tiles per program instead of64x32 and preserves represented BF16 words. Reuse its exact native-CUDA-repack/all65536scale-word/grouped-offset canary and paired actual-checkpoint costs on4090/5090. This is a bounded120s/1GiBGPU/8GiBhost operation, not another failed cache32 retry. A component improvement need not alone close the goal gap; combine only measured improvements and validate end to end. Reject failed cost cases without changing their5% gate. No memory cap or training arithmetic changes.',
        implementation_exists=True,GPU_admitted=False,model_admitted=False),
    historical_unique_CPU_tests=1230,remaining='Continuous600/all10windows/same-windowDRAM-PCIe-energy, matched longer native held-out seeds7/11 and whole-job equivalent-quality time/energy. Strict unexpected graphics-owner isolation remains unresolved.',
    goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
path=A/'first_principles_review_v165.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),first_local_failure_rank=2,compute_inactive_MiB=compute/2**20,other_inactive_MiB=other/2**20,unchanged_retry_admitted=False,goal_status='active')))

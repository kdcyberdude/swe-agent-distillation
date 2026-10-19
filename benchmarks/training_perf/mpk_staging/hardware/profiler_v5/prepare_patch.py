from pathlib import Path
import difflib,json,hashlib
HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source')
macro=r'''
// A global block namespace shared by split worker and scheduler launches.
// Combined-mode callers retain their original grid/block identities.
#define PROFILER_INIT_LOGICAL(buffer, logical_block, logical_blocks, group_idx, num_groups, pred) \
  if ((logical_block) == 0 && tb::get_thread_idx() == 0) {                       \
    entry.nblocks = (logical_blocks);                                          \
    entry.ngroups = (num_groups);                                              \
    (buffer)[0] = entry.raw;                                                    \
  }                                                                            \
  profiler_write_ptr = (buffer) + 1 + (logical_block) * (num_groups) + (group_idx); \
  profiler_write_stride = (logical_blocks) * (num_groups);                      \
  profiler_entry_tag_base = tb::encode_tag((logical_block) * (num_groups) + (group_idx), 0, 0); \
  profiler_write_thread_predicate = (pred);
'''
changes={}
rel='include/mirage/persistent_kernel/profiler.h';a=(BASE/rel).read_text();anchor='#define PROFILER_EVENT_START(event, event_no)';assert a.count(anchor)==1;changes[rel]=(a,a.replace(anchor,macro+'\n'+anchor))
rel='include/mirage/persistent_kernel/persistent_kernel.cuh';a=(BASE/rel).read_text();b=a
old='''  PROFILER_INIT(static_cast<uint64_t *>(config.profiler_buffer),
                0,
                1,
                (threadIdx.x % WORKER_NUM_THREADS == 0));'''
new='''  unsigned const profile_blocks = config.split_worker_scheduler
      ? config.num_workers + (config.num_local_schedulers + config.num_remote_schedulers) / SCHEDULERS_PER_BLOCK
      : tb::get_num_blocks();
  PROFILER_INIT_LOGICAL(static_cast<uint64_t *>(config.profiler_buffer),
                tb::get_block_idx(), profile_blocks, 0, 1,
                (threadIdx.x % WORKER_NUM_THREADS == 0));'''
assert b.count(old)==1;b=b.replace(old,new)
old='''    PROFILER_INIT(
        static_cast<uint64_t *>(config.profiler_buffer), 0, 1, (warp_id == 0));'''
new='''    unsigned const profile_blocks = config.split_worker_scheduler
        ? config.num_workers + (config.num_local_schedulers + config.num_remote_schedulers) / SCHEDULERS_PER_BLOCK
        : tb::get_num_blocks();
    unsigned const profile_block = config.split_worker_scheduler
        ? config.num_workers + tb::get_block_idx() : tb::get_block_idx();
    // Split scheduler block0 must not overwrite worker0's header/events.
    // Only warp0 writes this block's scheduler stream, as before.
    PROFILER_INIT_LOGICAL(static_cast<uint64_t *>(config.profiler_buffer),
        profile_block, profile_blocks, 0, 1, (warp_id == 0));'''
assert b.count(old)==1;b=b.replace(old,new);changes[rel]=(a,b)
patch=[]
for rel,(a,b) in changes.items():
 patch.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel));(HERE/Path(rel).name).write_text(b)
(HERE/'split_profiler_layout.patch').write_text(''.join(patch))
p=Path('benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/hardware/profiler_v5');(p/'source_pins_v1.json').write_text(json.dumps({'base':str(BASE),'files':{rel:{'before':hashlib.sha256(a.encode()).hexdigest(),'after':hashlib.sha256(b.encode()).hexdigest()} for rel,(a,b) in changes.items()}},indent=2)+'\n');print('split profiler layout patch prepared')

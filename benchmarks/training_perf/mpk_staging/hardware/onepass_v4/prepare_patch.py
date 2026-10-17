"""Implement MODE_ONEPASS control in isolated runtime header, no live mutations."""
from pathlib import Path
import difflib,hashlib,json
HERE=Path(__file__).parent
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v2/source')
REL='include/mirage/persistent_kernel/persistent_kernel.cuh'
a=(BASE/REL).read_text();b=a
old='''#ifdef MODE_ONLINE_NOTOKEN
        if (!prepare_next_batch(config, iteration_num))
#else
        if (!prepare_next_batch(config))
#endif'''
new='''#ifdef MODE_ONEPASS
        // prepare_kernel seeds END as the initial start marker. BEGIN's
        // broadcast increments every scheduler from iteration0 to1. Thus
        // only the initial marker starts work; the real all-leaves END
        // terminates. Never mutate caller token/position/KV/request metadata.
        if (iteration_num > 1) { __trap(); return; }
        bool const start_another_graph = (iteration_num == 0);
        if (!start_another_graph)
#elif defined(MODE_ONLINE_NOTOKEN)
        if (!prepare_next_batch(config, iteration_num))
#else
        if (!prepare_next_batch(config))
#endif'''
assert b.count(old)==1;b=b.replace(old,new)
old='''      } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
        iteration_num = iteration_num + 1;'''
new='''      } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
#ifdef MODE_ONEPASS
        // A second BEGIN broadcast is invalid in a single-graph launch.
        if (iteration_num != 0) { __trap(); return; }
#endif
        iteration_num = iteration_num + 1;'''
assert b.count(old)==1;b=b.replace(old,new)
old='  global_runtime_config.prompt_length = static_cast<int *>(meta_tensors[5]);'
new='''#ifndef MODE_ONEPASS
  global_runtime_config.prompt_length = static_cast<int *>(meta_tensors[5]);
#endif
  // ONEPASS retains the common meta ABI slot5 but deliberately ignores it.
  // Caller initializes explicit graph token/position/qo_indptr inputs.'''
assert b.count(old)==1;b=b.replace(old,new)
# Include ONEPASS in only the completion-event create, record/wait, and destroy
# blocks; do not enable offline request/page initialization or scheduling.
for needle in [
 '#ifdef MODE_OFFLINE\n  cudaEventCreateWithFlags(&global_runtime_config.worker_done_event,',
 '#ifdef MODE_OFFLINE\n    cudaEventRecord(global_runtime_config.worker_done_event,',
 '#ifdef MODE_OFFLINE\n  cudaEventDestroy(global_runtime_config.worker_done_event);']:
 assert b.count(needle)==1,needle
 b=b.replace(needle,needle.replace('#ifdef MODE_OFFLINE','#if defined(MODE_OFFLINE) || defined(MODE_ONEPASS)'))
(HERE/'persistent_kernel_onepass.cuh').write_text(b)
(HERE/'onepass_runtime.patch').write_text(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+REL,tofile='b/'+REL)))
pre=Path('benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/hardware/onepass_v4')
(pre/'source_pins_v1.json').write_text(json.dumps({'base':str(BASE/REL),'base_sha256':hashlib.sha256(a.encode()).hexdigest(),'patched_header_sha256':hashlib.sha256(b.encode()).hexdigest(),'patch_sha256':hashlib.sha256((HERE/'onepass_runtime.patch').read_bytes()).hexdigest()},indent=2)+'\n')
print('Onepass scheduler/start/termination and stream-completion patch prepared')

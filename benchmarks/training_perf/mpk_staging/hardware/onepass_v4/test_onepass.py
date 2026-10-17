"""CPU source/actual taskgraph structural controls, not GPU scheduler execution."""
import unittest,json,hashlib
from pathlib import Path
HERE=Path(__file__).parent
ROOT=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v2')
class OnepassTests(unittest.TestCase):
 def test_explicit_start_once_completion_terminate(self):
  text=(HERE/'persistent_kernel_onepass.cuh').read_text();section=text.split('#ifdef MODE_ONEPASS\n        // prepare_kernel',1)[1].split('#elif defined(MODE_ONLINE_NOTOKEN)',1)[0]
  self.assertIn('iteration_num > 1',section);self.assertIn('start_another_graph = (iteration_num == 0)',section);self.assertNotIn('prepare_next_batch(',section)
  self.assertIn('if (iteration_num != 0) { __trap(); return; }',text)
 def test_prompt_metadata_not_assumed_onepass(self):
  text=(HERE/'persistent_kernel_onepass.cuh').read_text();self.assertIn('#ifndef MODE_ONEPASS\n  global_runtime_config.prompt_length',text)
  self.assertEqual(text.count('#if defined(MODE_OFFLINE) || defined(MODE_ONEPASS)'),3)
 def test_done_events_create_record_wait_destroy(self):
  text=(HERE/'persistent_kernel_onepass.cuh').read_text()
  for call in ['cudaEventCreateWithFlags(&global_runtime_config.worker_done_event','cudaEventRecord(global_runtime_config.worker_done_event','cudaEventDestroy(global_runtime_config.worker_done_event)']:
   before=text.split(call,1)[0].rsplit('#if',1)[1];self.assertTrue(before.startswith(' defined(MODE_OFFLINE) || defined(MODE_ONEPASS)'))
  for name in ['worker_done_event','scheduler_done_event']:
   self.assertIn('cudaStreamWaitEvent(\n        default_stream, global_runtime_config.'+name,text)
 def test_actual_chain_counts_and_one_begin_and_all_leaves(self):
  x=json.loads((ROOT/'generated_mlp_chain_v1/chain_task_graph.json').read_text());tasks=x['all_tasks'];events=x['all_events'];self.assertEqual((len(tasks),len(events)),(220,6));self.assertEqual(tasks[1]['task_type'],10);self.assertEqual(tasks[1]['trigger_event'],1);self.assertEqual(events[1]['event_type'],903)
  counts=[0]*len(events);done={0};pending=list(range(1,len(tasks)))
  # Pure structural dependency closure from actual descriptor counters. No model
  # outputs, fake inference, queues, barriers or GPU progress are simulated.
  while pending:
   progressed=False
   for i in pending[:]:
    t=tasks[i];dep=t['dependent_event']
    if dep<2**32 and counts[dep]<events[dep]['num_triggers']:continue
    trigger=t['trigger_event']
    if trigger<2**32:counts[trigger]+=1
    done.add(i);pending.remove(i);progressed=True
   self.assertTrue(progressed,'actual graph has unresolved dependency cycle')
  self.assertEqual(counts[-1],events[-1]['num_triggers']);self.assertEqual(counts[-1],24)
if __name__=='__main__':unittest.main()

"""Native import/source dispatch proof and CPU wrapper restoration cases, no GPUs."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
import inference_31b_mtp4_isolated as candidate

assert candidate.IsolatedMTP4Scheduler._update_after_schedule is AsyncScheduler._update_after_schedule
assert candidate.IsolatedMTP4Scheduler._update_request_with_output is AsyncScheduler._update_request_with_output
# The generated native function is source-guarded on import. Its compiled code
# retains virtual callbacks, including MTP placeholders and six-step eligibility.
assert '_update_after_schedule' in candidate.ISOLATED_SCHEDULE.__code__.co_names
mode=Path('/tmp/MTP4-mode.json');steps=Path('/tmp/MTP4-steps.jsonl')
candidate.MODE,candidate.STEPS=mode,steps
native=candidate.AsyncScheduler.schedule
isolated=candidate.ISOLATED_SCHEDULE
cases=[]
try:
 for enabled,error in ((False,False),(True,False),(True,True)):
  mode.write_text(json.dumps(dict(phase='CPU',isolated=enabled,token_budget=1024)))
  obj=candidate.IsolatedMTP4Scheduler.__new__(candidate.IsolatedMTP4Scheduler)
  obj.max_num_scheduled_tokens=2048
  obj.running=[SimpleNamespace(request_id='a'),SimpleNamespace(request_id='b')]
  obj.waiting=[];obj.vllm_config=SimpleNamespace(max_concurrent_batches=7)
  called=[]
  def callback(self,throttle_prefills=False):
   called.append(self.max_num_scheduled_tokens)
   if error: raise RuntimeError('native scheduler failure')
   return SimpleNamespace(num_scheduled_tokens={'a':5},total_num_scheduled_tokens=5)
  candidate.ISOLATED_SCHEDULE=callback
  candidate.AsyncScheduler.schedule=callback
  try: output=obj.schedule()
  except RuntimeError:
   assert error
  else:
   assert not error and output.num_scheduled_tokens=={'a':5}
   assert [r.request_id for r in obj.running]==(['b','a'] if enabled else ['a','b'])
  assert called==[1024] and obj.max_num_scheduled_tokens==2048
  cases.append(dict(isolated=enabled,injected_native_failure=error,budget_restored=True))
finally:
 candidate.AsyncScheduler.schedule=native
 candidate.ISOLATED_SCHEDULE=isolated
assert not torch.cuda.is_initialized()
print(json.dumps(dict(CPU_only=True,GPU_devices=0,model_startups=0,
 native_generated_admission_source_guard_passed=True,native_virtual_MTP_placeholder_and_eligibility_methods_preserved=True,
 native_callback_in_compiled_schedule_preserved=True,wrapper_cases=cases,
 scope='Installed native source/callback identity plus CPU fake-output wrapper checks. No actual request/KV state, GPU protocol, numerical or performance proof. Eight original canaries and all18 frozen histories remain required.')))

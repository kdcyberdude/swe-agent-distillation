"""Drive the actual native allocator/async callbacks with six virtual GPU results."""
import json
from pathlib import Path
import runpy

fixture = runpy.run_path('/base_probe.py')
globals().update({name:fixture[name] for name in ('c','pool','block_size','hash_block_size',
    'StructuredOutputManager','Request','SamplingParams','AsyncScheduler')})
import torch
from vllm.v1.outputs import ModelRunnerOutput
from inference_31b_mtp4_lanes12 import TwelveLaneScheduler
from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE,STEPS

assert DecodePairsScheduler._update_after_schedule is AsyncScheduler._update_after_schedule
assert DecodePairsScheduler._update_request_with_output is AsyncScheduler._update_request_with_output
reports = {}
for kind,cls in (('singleton',TwelveLaneScheduler),('pairs',DecodePairsScheduler),
        ('pairs_mixed',DecodePairsScheduler),('pairs12',DecodePairsScheduler)):
    scheduler = cls(c,pool,StructuredOutputManager(c),block_size=block_size,hash_block_size=hash_block_size)
    requests = {}
    for i in range(12 if kind == 'pairs12' else 6):
        tokens = 8193 if kind == 'pairs_mixed' and i == 0 else 32
        request = Request(request_id=f'pairCPU{i}',prompt_token_ids=[1]*tokens,
            sampling_params=SamplingParams(temperature=0.,max_tokens=64),pooling_params=None)
        requests[request.request_id] = request; scheduler.add_request(request)
    MODE.write_text(json.dumps(dict(phase='CPU_'+kind,isolated=True,token_budget=1024)))
    pending,counts = [],[]
    for _ in range(300):
        due = [p for p in pending if p[0] <= scheduler.current_step+1]
        pending = [p for p in pending if p[0] > scheduler.current_step+1]
        for tick,scheduled,result in due: scheduler.update_from_output(scheduled,result)
        if not scheduler.has_requests() and not pending: break
        eligible = {r.request_id:r.next_decode_eligible_step for r in scheduler.running}
        output = scheduler.schedule()
        assert scheduler.max_num_scheduled_tokens == 1024 and not hasattr(scheduler,'_paired_decode_ids')
        rows = output.num_scheduled_tokens
        if any(n > 5 for n in rows.values()): assert len(rows) == 1
        counts.append(dict(step=scheduler.current_step,scheduled=dict(rows),total=output.total_num_scheduled_tokens))
        assert all(eligible.get(r,0) <= scheduler.current_step for r in rows)
        if rows:
            ids = list(rows)
            sampled = [[] if scheduler.requests[r].is_prefill_chunk else
                [42]*(1+len(output.scheduled_spec_decode_tokens.get(r,()))) for r in ids]
            result = ModelRunnerOutput(req_ids=ids,req_id_to_index={r:i for i,r in enumerate(ids)},sampled_token_ids=sampled)
            pending.append((scheduler.current_step+6,output,result))
    else: raise AssertionError('Native virtual-result drain did not finish within300steps')
    assert all(list(r.output_token_ids) == [42]*64 for r in requests.values())
    assert not pending and not scheduler.has_requests()
    paired = [r for r in counts if len(r['scheduled']) == 2]
    if kind.startswith('pairs'):
        assert paired and all(all(n <= 5 for n in r['scheduled'].values()) for r in paired)
    else: assert not paired
    if kind == 'pairs_mixed': assert max(r['total'] for r in counts) == 1024
    reports[kind] = dict(native_steps=len(counts),paired_batches=len(paired),
        completed_requests=len(requests),all_requests_completed64_native_output_tokens=True,
        positive_model_batches=sum(r['total'] > 0 for r in counts),
        max_batch_tokens=max(r['total'] for r in counts),
        dispatches=counts)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_tensors=0,
    native_allocator_and_async_callbacks=True,native_eligibility_not_bypassed=True,
    comparisons=reports,scope='Actual12slot/1Kdispatch/2Kbuffers/native26114block allocator and original async callbacks. '
    'Six/twelve32-token CPU prompts plus a separate mixed8193/32token case; all prefill chunks stay singleton. '
    'Virtual original-shaped runner results return six steps later, accepting four draft tokens. '
    'Both schedulers finish the same64-token output ledger per request, without early decode or leaked scheduler state. '
    'No GPU/model numerical/performance/quality evidence; native step counts are not timing or MFU.')))

"""Integer native KV capacity for a possible18-request successor; no model/GPU."""
import ast
import contextlib
import copy
import inspect
import io
import json
from pathlib import Path
import runpy
import textwrap

with contextlib.redirect_stdout(io.StringIO()):fixture=runpy.run_path('/base_probe.py')
globals().update({name:fixture[name] for name in ('c','pool','block_size','hash_block_size','StructuredOutputManager','Request','SamplingParams','AsyncScheduler')})
import torch
from vllm.v1.outputs import ModelRunnerOutput
from inference_31b_mtp4_lanes12 import TwelveLaneScheduler
from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE

# The CPU prototype changes only the constructor's request-count guard and
# calls the same native AsyncScheduler constructor directly. No callbacks,
# allocator, eligibility, dispatch budget or speculative bookkeeping change.
original=ast.parse(textwrap.dedent(inspect.getsource(TwelveLaneScheduler.__init__)))
tree=copy.deepcopy(original);function=tree.body[0];call=function.body[0].value
assert ast.unparse(call.func)=='super().__init__'
call.func=ast.Attribute(value=ast.Name(id='AsyncScheduler',ctx=ast.Load()),attr='__init__',ctx=ast.Load())
call.args.insert(0,ast.Name(id='self',ctx=ast.Load()))
changed=[]
for node in ast.walk(function):
    if isinstance(node,ast.Compare) and ast.unparse(node.left)=='self.max_num_running_reqs':
        assert len(node.comparators)==1 and ast.literal_eval(node.comparators[0])==12
        node.comparators[0]=ast.Constant(18);changed.append(node)
assert len(changed)==1
candidate=copy.deepcopy(ast.fix_missing_locations(tree))
call.func=copy.deepcopy(original.body[0].body[0].value.func);call.args.pop(0);changed[0].comparators[0]=ast.Constant(12)
assert ast.dump(tree,include_attributes=False)==ast.dump(original,include_attributes=False)
namespace=TwelveLaneScheduler.__init__.__globals__.copy();exec(compile(candidate,'<CPU-only-native18-constructor>','exec'),namespace)
class CPUOnlyEighteenPairs(DecodePairsScheduler):
    __init__=namespace['__init__']
assert CPUOnlyEighteenPairs._update_after_schedule is AsyncScheduler._update_after_schedule
assert CPUOnlyEighteenPairs._update_request_with_output is AsyncScheduler._update_request_with_output
reports=[]
for lanes,cls in ((12,DecodePairsScheduler),(18,CPUOnlyEighteenPairs)):
    c.scheduler_config.max_num_seqs=lanes
    for tokens in (8193,31489,32704):
        scheduler=cls(c,pool,StructuredOutputManager(c),block_size=block_size,hash_block_size=hash_block_size)
        assert scheduler.max_num_running_reqs==lanes and c.max_in_flight_tokens==14336 and c.max_concurrent_batches==7
        requests={}
        for index in range(lanes):
            request=Request(request_id=f'CPU{lanes}_{tokens}_{index}',prompt_token_ids=[1]*tokens,
                sampling_params=SamplingParams(temperature=0.,max_tokens=64),pooling_params=None)
            requests[request.request_id]=request;scheduler.add_request(request)
        MODE.write_text(json.dumps(dict(phase='CPU_capacity_only',isolated=True,token_budget=1024)))
        pending=[];preemptions=set();minimum_free=pool.num_blocks;maximum_running=0;positive=0
        for step in range(5000):
            due=[entry for entry in pending if entry[0]<=scheduler.current_step+1]
            pending=[entry for entry in pending if entry[0]>scheduler.current_step+1]
            for tick,scheduled,result in due:scheduler.update_from_output(scheduled,result)
            if not scheduler.has_requests() and not pending:break
            output=scheduler.schedule();rows=output.num_scheduled_tokens
            preemptions.update(output.preempted_req_ids or ())
            maximum_running=max(maximum_running,len(scheduler.running))
            minimum_free=min(minimum_free,scheduler.kv_cache_manager.block_pool.get_num_free_blocks())
            assert scheduler.max_num_scheduled_tokens==1024 and len(rows)<=2
            if rows:
                positive+=1;ids=list(rows)
                sampled=[[] if scheduler.requests[r].is_prefill_chunk else [42]*(1+len(output.scheduled_spec_decode_tokens.get(r,()))) for r in ids]
                result=ModelRunnerOutput(req_ids=ids,req_id_to_index={r:i for i,r in enumerate(ids)},sampled_token_ids=sampled)
                pending.append((scheduler.current_step+6,output,result))
        complete=all(list(request.output_token_ids)==[42]*64 for request in requests.values())
        reports.append(dict(requests=lanes,prompt_tokens=tokens,maximum_combined_tokens=tokens+64,
            completed_every64token_ledger=complete,remaining_requests=scheduler.has_requests(),
            remaining_callbacks=len(pending),maximum_running=maximum_running,minimum_free_native_blocks=minimum_free,
            preempted_request_count=len(preemptions),native_steps=step,positive_batches=positive))
        assert complete and not pending and not scheduler.has_requests(),reports[-1]
assert not torch.cuda.is_initialized()
print(json.dumps(dict(CPU_only=True,GPU_devices=0,model_startups=0,native_pool_blocks=pool.num_blocks,
    constructor_inverse_AST_proof=True,native_inflight_reservation=14336,dispatch_budget=1024,compile_capacity=2048,
    reports=reports,scope='Exploratory integer allocator/callback capacity using the previous12-request GPU pool26114blocks.18-request GPU input/graph buffers may reduce actual available blocks, so no live18 memory/performance/numerical qualification. All native six-step callbacks/eligibility/allocator and1Kchunks remain. Existing parent dispatch metadata still labels max_requests12; it is not a production18 scheduler or ready GPU manifest.')))

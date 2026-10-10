"""Prepare/prove one fixed placement from one bounded actual document pass, CPU only."""
import ast
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-hardware-aware-placement-resume-20261010-'
POLICY = H/(PREFIX+'policy-v1.json'); PROOF = H/(PREFIX+'proof-v1.json')
PREP = H/'sft31-current-replica-original6-training-resume-20261010-preparation-v2.json'
SCHEDULE = H.parent/'varying_input.py'
WORKER = H/'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py'
LIMIT = 32*2**20; logical = 0; checks = []; began = time.monotonic()
resource.setrlimit(resource.RLIMIT_AS, (512*2**20,512*2**20)); signal.alarm(60)
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {44}
assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
assert not POLICY.exists() and not PROOF.exists(), 'No overwrite or unneeded document rerun'


class NoFramework:
    def find_spec(self, name, *_):
        if name.split('.')[0] in ('torch','numpy','triton','pynvml','transformers'): raise AssertionError('CPU-only framework blocker')


sys.meta_path.insert(0, NoFramework())


def read(path):
    global logical
    size = path.stat().st_size; assert size <= 4*2**20 and logical+size <= LIMIT
    data = path.read_bytes(); logical += len(data); assert len(data) == size
    return data, {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}


def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def digest(value): return hashlib.sha256(canonical(value)).hexdigest()
def ok(name, value): assert value, name; checks.append(name)
def bijection(order): return len(order) == 6 and all(type(i) is int for i in order) and sorted(order) == list(range(6))


raw, prep_pin = read(PREP); prep = json.loads(raw)
args = prep['worker_arguments_by_arm']['candidate']; fixture = Path(args[args.index('--inputs')+1])
retained = prep['replica_original6']['schedule']; fixture_pin = retained['fixture']
ok('exact_original6_model_trajectory_assignment', args[args.index('--model')+1] == '31b' and args[args.index('--assignment')+1] == 'original' and args[args.index('--repeats')+1] == '6' and '--trajectory' in args)
ok('fixture_extent_declared_before_onepass', fixture.stat().st_size == fixture_pin['bytes'] == 1192865 and prep['source_sha256'][str(fixture)] == fixture_pin['sha256'])
# This is the only actual token-document read in this process or preparation.
raw, actual_fixture_pin = read(fixture); ok('actual_onepass_full_fixture_SHA', actual_fixture_pin['sha256'] == fixture_pin['sha256'])
document = json.loads(raw); del raw
source, schedule_pin = read(SCHEDULE); module = types.ModuleType('actual_cpu_BatchSchedule'); exec(compile(source,str(SCHEDULE),'exec'),module.__dict__)
schedule = module.BatchSchedule(document)
ok('six_canonical_batch_hashes_unchanged', schedule.hashes == retained['batch_sha256'])
ok('warm0_updates1through6_unchanged', [schedule.index(i) for i in range(7)] == [0,0,1,2,3,4,5])
ok('productive_token_totals_unchanged', schedule.totals(6) == {'global_input_tokens':58910,'global_target_tokens':2365})
source, worker_pin = read(WORKER); text = source.decode(); tree = ast.parse(text)
assignments = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n,ast.Assign)]
ok('actual_original_loss_world_global_target_mean', 'loss = -logprobs.sum() * world / data[\'global_target_tokens\']' in assignments)
ok('actual_original_warmup_reset_Adam', 'reset = not args.trajectory or repetition <= 1' in assignments and 'optimizer = torch.optim.AdamW(parameters, lr=1e-05)' in assignments)
ok('actual_original_clip_and_step_source', 'p.grad.mul_(min(1., 1. / norm))' in text and 'optimizer.step()' in text)
ok('existing_source_route_not_implemented', 'if varying and (not args.trajectory or args.assignment != "original"' in text and 'for e in batch["examples"][rank::world]' in text)
for order in ([0,1,2,3,4,4],[0,1,2,3,4,6],[0,1,2,3,4],[False,1,2,3,4,5]): ok('invalid_bijection_reject_'+repr(order), not bijection(order))

slots = [0,1,5,2,3,4]; batches = []; instances = []; original_lengths = [[] for _ in range(6)]; placed_lengths = [[] for _ in range(6)]
for index,batch in enumerate(schedule.batches):
    examples = batch['examples']; lengths = [len(e['input_ids']) for e in examples]
    longest = sorted(range(6),key=lambda i:(-lengths[i],i)); order = [None]*6
    for rank, example in zip(slots,longest): order[rank] = example
    ok('batch'+str(index)+'_bijection_heuristic', bijection(order) and {order[r] for r in (0,1,5)} == set(longest[:3]))
    ok('batch'+str(index)+'_2048_length_bound', all(0 < n <= 2048 for n in lengths))
    rows = []; native_symbols = {}; placed_symbols = {}
    for example_index,e in enumerate(examples):
        ids = e['input_ids']; positions = list(range(e['loss_start'],len(ids))); instance = e['source']['instance_id']; instances.append(instance)
        rows.append(dict(original_example_index=example_index,instance_id=instance,input_tokens=len(ids),target_tokens=len(positions),loss_start=e['loss_start'],
            input_ids_sha256=digest(ids),supervised_positions_sha256=digest(positions),unchanged_example_sha256=digest(e)))
        for position in positions: native_symbols[(example_index,position)] = Fraction(1,batch['global_target_tokens'])
    for rank,example_index in enumerate(order):
        e = examples[example_index]
        # Exact symbolic coefficients after world6 scaling and collective mean.
        for position in range(e['loss_start'],len(e['input_ids'])):
            placed_symbols[(example_index,position)] = Fraction(6,batch['global_target_tokens'])*Fraction(1,6)
        ok('batch'+str(index)+'_rank'+str(rank)+'_intact_ids_suffix', digest(e['input_ids']) == rows[example_index]['input_ids_sha256'] and digest(list(range(e['loss_start'],len(e['input_ids'])))) == rows[example_index]['supervised_positions_sha256'])
        original_lengths[rank].append(lengths[rank]); placed_lengths[rank].append(lengths[example_index])
    ok('batch'+str(index)+'_exact_symbolic_global_objective', native_symbols == placed_symbols and len(placed_symbols) == batch['global_target_tokens'])
    ok('batch'+str(index)+'_reject_local_example_mean', any(Fraction(1,6*e['target_tokens']) != Fraction(1,batch['global_target_tokens']) for e in examples))
    batches.append(dict(batch_index=index,unchanged_global_batch_sha256=schedule.hashes[index],global_input_tokens=batch['global_input_tokens'],
        global_target_tokens=batch['global_target_tokens'],order_by_rank=order,input_tokens_original_rank_order=lengths,
        input_tokens_candidate_rank_order=[lengths[i] for i in order],examples=rows))
ok('all_36_instance_IDs_unique_unchanged', len(instances) == len(set(instances)) == 36)
ok('retained_original_per_rank_lengths_join', original_lengths == [c['tokens_by_productive_batch'] for c in prep['replica_original6']['actual_six_schedule_count_cases']])
ok('fixture_document_and_global_hashes_still_unchanged_in_memory', schedule.hashes == [digest(b) for b in document['batches']])
GPUs = [dict(rank=r,physical_GPU=r,UUID=prep['GPU_UUIDs'][r],model='RTX5090' if r in (0,1,5) else 'RTX4090',
    unchanged_training_memory_cap_MiB=prep['budget']['GPU_memory_MiB'][str(r)],original_observed_max_input_tokens=max(original_lengths[r]),
    candidate_max_input_tokens=max(placed_lengths[r]),candidate_exceeds_original_rank_max=max(placed_lengths[r])>max(original_lengths[r]),new_placement_fit='UNKNOWN') for r in range(6)]
policy = dict(schema='held_fixed_large_SFT_hardware_aware_placement_policy_v1',prepared_UTC=datetime.now(timezone.utc).isoformat(),
    default_off=True,dispatch_allowed=False,training_route_implemented=False,expected_gain='UNKNOWN',
    rule='Stable descending intact-example input length, original index breaks ties; assign in rank order[0,1,5,2,3,4]. Longest3 to5090, remaining3 to4090. Simple heuristic, not timing-optimal.',
    fixture=actual_fixture_pin,original6_preparation=prep_pin,schedule_source=schedule_pin,selected_worker_source=worker_pin,
    world=6,GPUs=GPUs,batches=batches,distinct_instances=36,productive_input_tokens=58910,productive_target_tokens=2365,
    digest_encoding='SHA256 of sorted-key compact JSON; token/suffix hashes are exact represented integer sequences.',
    objective='Unchanged -sum(logprobs)*world/global_target_tokens, followed by unchanged collective mean; no local/example averaging.',
    state_protocol='Warmup0 uses batch0; restore exact initializer/fresh AdamW lr1e-5 before update1; productive updates1..6 use original batches0..5 continuously.',
    new_numerical_reduction_cohort_required=True,qualification={k:False for k in ('numerical','pilot','broader_quality','performance','hardware_limit')},
    memory_scope='Original per-card memory caps and2048 source-length bound unchanged. New placement has not been tested for fit; old rank-input references and reduction hashes do not qualify it.',
    CPU_preparation_cost=dict(physical_CPU=44,math_threads=1,RAM_bytes=512*2**20,deadline_seconds=60,source_metadata_read_ceiling_bytes=LIMIT,
        actual_document_passes=1,actual_document_bytes=actual_fixture_pin['bytes'],retained_safetensor_bytes_read=0,framework_GPU_calls=0,training_updates=0))
body = json.dumps(policy,indent=2,allow_nan=False)+'\n'; assert len(body.encode()) < 64*2**10; POLICY.write_text(body)
proof = dict(status='FIXED_PLACEMENT_ONEPASS_DOCUMENT_AND_SYMBOLIC_OBJECTIVE_PROOF_PASS_NO_TRAINING_BINDING',
    policy={'path':str(POLICY),'bytes':len(body.encode()),'sha256':hashlib.sha256(body.encode()).hexdigest()},
    source={'path':str(Path(__file__).resolve()),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    checks=checks,check_count=len(checks),logical_source_metadata_document_bytes=logical,actual_document_passes=1,actual_document_bytes=actual_fixture_pin['bytes'],
    CPU_seconds=time.monotonic()-began,framework_GPU_calls=0,retained_safetensor_bytes_read=0,training_updates=0,
    qualification=policy['qualification'],proof_scope='One actual token JSON read/hash/parse; real BatchSchedule, intact-ID/suffix pins, six bijections and exact rational token coefficients. No numerical GPU reduction, runtime route, memory fit or performance proof.')
PROOF.write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n'); signal.alarm(0)
print(json.dumps({'status':proof['status'],'checks':len(checks),'read_bytes':logical,'CPU_seconds':proof['CPU_seconds'],'policy':proof['policy']}))

"""CPU-only fixed rank-placement source transform; no training worker or dispatch."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY = HERE/'sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json'
POLICY_BYTES = 27495
POLICY_SHA256 = 'c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31'
COHORT = 'large_SFT_fixed_hardware_aware_rank_placement_v1'


def require(ok, message):
    if not ok: raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_policy():
    require(POLICY.stat().st_size == POLICY_BYTES <= 64*2**10, 'Bounded fixed placement policy')
    data = POLICY.read_bytes()
    require(len(data) == POLICY_BYTES and hashlib.sha256(data).hexdigest() == POLICY_SHA256, 'Exact immutable fixed policy bytes')
    return json.loads(data)


class Placement:
    def __init__(self,batches,orders):
        self.batches = batches
        self.orders = orders
        self.policy_sha256 = POLICY_SHA256

    def select(self,batch,rank):
        require(type(rank) is int and 0 <= rank < 6 and type(batch.get('batch_index')) is int, 'Fixed six-rank selector')
        index = batch['batch_index']
        require(0 <= index < 6 and batch is self.batches[index], 'Same validated global batch object')
        return [batch['examples'][self.orders[index][rank]]]


def prepare(schedule, *, model, trajectory, world, uuids):
    policy = load_policy()
    require(model == '31b' and trajectory is True and world == 6 and schedule.varying is True,
            'Large SFT six-GPU continuous changing-batch route only')
    require(policy['default_off'] is True and policy['dispatch_allowed'] is False and policy['world'] == world
            and policy['new_numerical_reduction_cohort_required'] is True and not any(policy['qualification'].values())
            and list(uuids) == [g['UUID'] for g in policy['GPUs']], 'Fixed policy/hardware and separate qualification cohort')
    require(len(schedule.batches) == 6 and schedule.hashes == [b['unchanged_global_batch_sha256'] for b in policy['batches']]
            and schedule.totals(6) == dict(global_input_tokens=58910,global_target_tokens=2365), 'All original six global batch hashes and token totals')
    orders = []
    for index,(batch,pinned) in enumerate(zip(schedule.batches,policy['batches'])):
        order = pinned['order_by_rank']
        require(batch['batch_index'] == pinned['batch_index'] == index and len(order) == 6
                and all(type(i) is int for i in order) and sorted(order) == list(range(6)), 'Per-batch six-element bijection')
        require(batch['global_input_tokens'] == pinned['global_input_tokens'] and batch['global_target_tokens'] == pinned['global_target_tokens']
                and len(batch['examples']) == len(pinned['examples']) == 6, 'Unchanged per-batch input/target normalization')
        for original_index,(example,evidence) in enumerate(zip(batch['examples'],pinned['examples'])):
            ids, start = example['input_ids'], example['loss_start']
            require(evidence['original_example_index'] == original_index and example['source']['instance_id'] == evidence['instance_id']
                    and len(ids) == evidence['input_tokens'] <= 2048 and start == evidence['loss_start']
                    and len(ids)-start == example['target_tokens'] == evidence['target_tokens']
                    and digest(ids) == evidence['input_ids_sha256'] and digest(list(range(start,len(ids)))) == evidence['supervised_positions_sha256']
                    and digest(example) == evidence['unchanged_example_sha256'], 'Exact represented intact example and supervised suffix')
        orders.append(tuple(order))
    return Placement(schedule.batches,tuple(orders))


# Parent supplies only _placement_route in the compiled source's private globals.
# All other training/optimizer/norm/kernel expressions remain byte-identical.
SEAMS = (
    ('    varying = schedule.varying',
     '    varying = schedule.varying\n    _placement = _placement_route.prepare(schedule, model=args.model, trajectory=args.trajectory, world=world, uuids=uuids)'),
    ('    order = list(range(len(data["examples"])))',
     '    order = list(_placement.orders[0])'),
    ('for e in batch["examples"][rank::world]',
     'for e in _placement.select(batch, rank)'),
    ('"assignment": args.assignment, "example_order": order,',
     '"assignment": "hardware_aware_fixed_policy", "example_order": order,\n                   "placement_policy_sha256": _placement.policy_sha256,\n                   "placement_orders_by_batch": _placement.orders,\n                   "numerical_cohort": _placement_route.COHORT,')
)


def inverse(source):
    for old,new in reversed(SEAMS):
        require(source.count(new) == 1, 'Unambiguous inverse placement seam')
        source = source.replace(new,old)
    return source


def transform(source):
    original = source
    for old,new in SEAMS:
        require(source.count(old) == 1 and new not in source, 'Exact unbound placement seam; no duplicate binding')
        source = source.replace(old,new)
    require(inverse(source) == original, 'Whole training source byte inverse')
    return source


if __name__ == '__main__':
    print('{"default_off":true,"training_workers":0,"GPU_calls":0,"token_document_reads":0}')

"""Default-off exact fixed placement with per-update rank selection witnesses."""
import hashlib,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD='sft31-current-hardware-aware-placement-resume-20261010-'
ROUTE=HERE/(OLD+'training-route-v1.py')
raw=ROUTE.read_bytes()
if hashlib.sha256(raw).hexdigest()!='04850c4694429c929739c15a449560dd49915c5a7cf320eb1d3b59d796179fea':raise ValueError('Frozen exact placement algorithm')
spec=importlib.util.spec_from_file_location('private_exact_placement_algorithm',ROUTE)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
require,COHORT=prior.require,prior.COHORT
EXTRA=(('        data, tensors = schedule.batches[batch_index], batch_tensors[batch_index]',
        '        data, tensors = schedule.batches[batch_index], batch_tensors[batch_index]\n        _placement_witness = _placement.witness(batch_index, rank)'),
       ('global_input_tokens=data["global_input_tokens"], global_target_tokens=data["global_target_tokens"],',
        'global_input_tokens=data["global_input_tokens"], global_target_tokens=data["global_target_tokens"],\n                placement_witness=_placement_witness,'))
def witness(policy,index,rank):
    require(type(index) is int and 0<=index<6 and type(rank) is int and 0<=rank<6,'Exact batch/rank witness')
    batch=policy['batches'][index];original=batch['order_by_rank'][rank];example=batch['examples'][original]
    return dict(policy_sha256=prior.POLICY_SHA256,numerical_cohort=COHORT,batch_index=index,rank=rank,
        original_example_index=original,unchanged_global_batch_sha256=batch['unchanged_global_batch_sha256'],
        **{key:example[key] for key in ('instance_id','input_tokens','target_tokens','loss_start','input_ids_sha256','supervised_positions_sha256','unchanged_example_sha256')})
class Placement(prior.Placement):
    def witness(self,index,rank):return witness(self.policy,index,rank)
def prepare(schedule,**kwargs):
    selected=prior.prepare(schedule,**kwargs)
    result=Placement(selected.batches,selected.orders);result.policy=prior.load_policy()
    return result
def transform(source):
    changed=prior.transform(source)
    for before,after in EXTRA:
        require(changed.count(before)==1 and after not in changed,'Exact placement witness seam')
        changed=changed.replace(before,after,1)
    require(inverse(changed)==source,'Whole current tensor-source placement/witness inverse')
    return changed
def inverse(source):
    for before,after in reversed(EXTRA):
        require(source.count(after)==1,'Exact rank-witness inverse');source=source.replace(after,before,1)
    return prior.inverse(source)
if __name__=='__main__':print('{"default_off":true,"GPU_calls":0}')

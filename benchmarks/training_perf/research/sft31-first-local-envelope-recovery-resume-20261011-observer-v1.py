"""Default-off immutable envelope successor; original observer arithmetic unchanged."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
_provider = HERE/'sft31-placement-replay-first-local-divergence-prep-resume-20261011-observer-v1.py'
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '9e4d5721984574cf6649104c5bc7cb3464437d9813163c39e3cb7d8c3a8f63b2':
    raise ValueError('Exact immutable first-local source')
_original_alias = _raw.decode()
_changes = (("        require(all(self.example[key] == self.target[key]\n                    for key in ('instance_id', 'repo', 'input_tokens', 'target_tokens'))\n                and self.target['input_tokens'] == 1627,\n                'Exact represented original example4 identity and length')", "        identity = self.example\n        if self.arm == 'candidate':\n            batch = self.plan['original_corpus']['batches'][0]\n            placement = self.plan['hardware_aware_placement']\n            policy_ref = placement['policy']\n            policy_raw = Path(policy_ref['path']).read_bytes()\n            require(len(policy_raw) == policy_ref['bytes'] <= 64*2**10\n                    and hashlib.sha256(policy_raw).hexdigest() == policy_ref['sha256'],\n                    'Exact admitted immutable placement policy source')\n            policy_data = json.loads(policy_raw)\n            require(type(self.example['original_example_index']) is int\n                    and self.example['original_example_index'] == 4\n                    and self.example['rank'] == runtime.rank == 5\n                    and self.example['batch_index'] == 0\n                    and placement['orders'][0][5] == policy_data['batches'][0]['order_by_rank'][5] == 4\n                    and self.example['policy_sha256'] == policy_ref['sha256']\n                    and self.example['numerical_cohort'] == placement['numerical_cohort']\n                    and self.example['unchanged_global_batch_sha256'] == batch['sha256']\n                        == policy_data['batches'][0]['unchanged_global_batch_sha256'],\n                    'Exact candidate example4/rank5/batch0/global-source/policy join')\n            original = policy_data['batches'][0]['examples'][4]\n            require(all(self.example[key] == original[key] for key in\n                    ('instance_id', 'input_tokens', 'target_tokens', 'loss_start',\n                     'input_ids_sha256', 'supervised_positions_sha256', 'unchanged_example_sha256')),\n                    'All represented placement witness fields unchanged')\n            identity = batch['per_rank'][4]\n            require(all(identity[key] == self.example[key]\n                    for key in ('instance_id', 'input_tokens', 'target_tokens'))\n                    and identity['repo'] == self.target['repo'],\n                    'Original corpus repo and represented example identity joined')\n        require(all(identity[key] == self.target[key]\n                    for key in ('instance_id', 'repo', 'input_tokens', 'target_tokens'))\n                and self.target['input_tokens'] == 1627,\n                'Exact represented original example4 identity and length')"),)
_alias_source = _original_alias
for _before, _after in _changes:
    if _alias_source.count(_before) < 1 or _after in _alias_source:
        raise ValueError('Exact outer-plan handoff or owned source identity seam')
    _alias_source = _alias_source.replace(_before, _after)
_alias_inverse = _alias_source
for _before, _after in reversed(_changes):
    _alias_inverse = _alias_inverse.replace(_after, _before)
if _alias_inverse != _original_alias:
    raise ValueError('Whole frozen source inverse')
exec(compile(_alias_source, __file__+':outer_plan_envelope_inverse', 'exec'), globals())

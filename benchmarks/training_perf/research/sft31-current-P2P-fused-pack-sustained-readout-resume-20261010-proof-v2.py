"""SR V2 source controls: exact TPv5 rank map and upfront root contract; no actual reads."""
import ast
import hashlib
from pathlib import Path

_v2_proof_here = Path(__file__).resolve().parent
_v2_proof_prefix = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
_v2_proof_path = _v2_proof_here / (_v2_proof_prefix + 'proof-v1.py')
_v2_proof_raw = _v2_proof_path.read_text()
if hashlib.sha256(_v2_proof_raw.encode()).hexdigest() != 'a0a88b913e0840bf53cfd7a1865743f21ff5b4b55b1ecda6be934f9ce62ed5bd':
    raise ValueError('Frozen SR V1 scalar/export proof')

_v2_controls_source = '''def v2_controls(wrapper, reader, runtime, meta, composed):
    tp = 'sft31-current-ten-minute-sustained-resume-20261010-'
    old_path, new_path = H / (tp + 'runtime-reader-v4.py'), H / (tp + 'runtime-reader-v5.py')
    old, new = old_path.read_text(), new_path.read_text()
    before = "require(len(perrank)==6 and len(set(initials))==1,'Common actual initial220 all6')"
    after = "require(len(perrank)==6 and initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']],'Allsix rank-specific initial220 shards exactly match corresponding retained control ranks')"
    assert ref(new_path)['sha256'] == 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'
    assert wrapper.change(old, ((before, after),)) == new
    canonical_path = H / (tp + 'root-runtime-review-integration-v5.json')
    assert ref(canonical_path)['sha256'] == '48e37afec12b6789faa5d336999d0b30bcd01b6b6baed58f1e096f895e0afbd8'
    canonical = json.loads(canonical_path.read_text())
    identities = [format(i + 1, '064x') for i in range(6)]
    prior = {'per_rank': [{'initial_adapter_sha256': value} for value in identities]}
    env = dict(perrank=list(range(6)), initials=identities, prior_result=prior, require=wrapper.require)
    exec(compile(after, '<actual_TPv5_rank_map_guard>', 'exec'), env)
    try: exec(compile(before, '<frozen_TPv4_rejected_control>', 'exec'), env)
    except ValueError: pass
    else: raise AssertionError('Superseded TPv4 guard accepted distinct valid rank shards')
    for wrong in (identities[::-1], identities[:-1]):
        try: exec(compile(after, '<actual_TPv5_rank_map_guard>', 'exec'), {**env, 'initials': wrong})
        except ValueError: pass
        else: raise AssertionError('TPv5 rank map accepted swapped or missing rank')
    require = {'GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed',
        'root_authorized_after_C0', 'leases_released', 'cost', 'job_label', 'reader',
        'lease_provider', 'state_descriptor_provider'}
    review = {key: True for key in require}
    review.update(lease_provider=canonical['lease_provider'], state_descriptor_provider=canonical['state_descriptor_provider'])
    class GuardMetadata:
        def __init__(self): self.calls = []
        def pinned(self, value): self.calls.append(value)
    accepted = GuardMetadata(); wrapper.root_review_contract(review, accepted)
    assert accepted.calls == [canonical['lease_provider'], canonical['state_descriptor_provider']]
    for key in require:
        missing = {k: v for k, v in review.items() if k != key}; denied = GuardMetadata()
        try: wrapper.root_review_contract(missing, denied)
        except ValueError: pass
        else: raise AssertionError('Upfront root gate accepted missing ' + key)
        assert not denied.calls
    for key in ('lease_provider', 'state_descriptor_provider'):
        wrong = {**review, key: {**review[key], 'sha256': '0' * 64}}
        try: wrapper.root_review_contract(wrong, GuardMetadata())
        except ValueError: pass
        else: raise AssertionError('Upfront root gate accepted changed source pin')
    wrapper.root_review_contract(review, meta)
    main = definition(reader._composed_source, 'main')
    gate_index = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Name) and n.value.func.id == '_root_review_contract')
    close_index = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Name) and n.value.func.id == 'close')
    assert gate_index < close_index
    runtime_source = next(source for filename, source in composed if filename.endswith(':whole_TP_runtime_inverse'))
    assert after in runtime_source and before not in runtime_source
    assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in runtime_source
    assert "actual['parameter_names']==prior_result['per_rank'][rank]['parameter_names']" in runtime_source
    root_helper = H / (wrapper.WORKER_PREFIX + 'root-admit-sustained-v4.py')
    assert ref(root_helper)['sha256'] == '97f4d1a6af12654709b96f781d486455496d3938879b288a99b6951c116e1ad9'
    return dict(canonical_whole_TPv4_to_V5_one_rank_map_inverse=True,
        distinct_rank_shards_pass_and_swapped_missing_reject=True, existing_each_rank_hash_and_parameter_names_preserved=True,
        all11_missing_root_keys_reject_before_any_source_provider_read=True,
        exact_lease_and_state_provider_pins_pass_changed_reject=True, upfront_gate_precedes_actual_close=True,
        canonical_TPv5=ref(new_path), canonical_review=ref(canonical_path), root_sustained_helper=ref(root_helper),
        required_root_review_fields=sorted(require), generated_runtime_bound_field='postrun_source_archive_closure')


'''
_v2_proof_seams = (
    ('def main():', _v2_controls_source + 'def main():'),
    ('os.sched_getaffinity(0) == {44}', 'os.sched_getaffinity(0) == {45}'),
    ("PREFIX + 'reader-v1.py'", "PREFIX + 'reader-v2.py'"),
    ("PREFIX + 'preparation-v1.json'", "PREFIX + 'preparation-v2.json'"),
    ('    reader._checkpoint_mount(meta, prepared)', '    reader._prepared_workload(meta)'),
    ('prepared_checkpoint_and_sustained_workload_gate_passed', 'prepared_sustained_workload_exact_and_checkpoint_guard_reused'),
    ('actual-finite-gate-v1.json', 'actual-finite-gate-v2.json'),
    ('actual-finite-closure-v1.json', 'actual-finite-closure-v2.json'),
    ('actual-reader-failure-v1.json', 'actual-reader-failure-v2.json'),
    ('sustained_actualN_reader_failure_v1', 'sustained_actualN_reader_failure_v2'),
    ('    export = export_checks(wrapper, reader)',
     '    export = export_checks(wrapper, reader)\n    v2 = v2_controls(wrapper, reader, runtime, meta, composed)'),
    ('    result = dict(schema=',
     "    gates.update({key:value for key,value in v2.items() if type(value) is bool})\n    result = dict(v2_source_controls=v2, new_protected_fields=[], actual_model_accesses=0, schema="),
    ('sustained_actualN_reader_source_scalar_preparation_v1', 'sustained_actualN_reader_source_scalar_preparation_v2'),
)
_v2_proof_source = _v2_proof_raw
for _before, _after in _v2_proof_seams:
    if not _v2_proof_source.count(_before):
        raise ValueError('SR V2 proof seam missing: ' + _before[:80])
    _v2_proof_source = _v2_proof_source.replace(_before, _after)
_v2_proof_inverse = _v2_proof_source
for _before, _after in reversed(_v2_proof_seams):
    _v2_proof_inverse = _v2_proof_inverse.replace(_after, _before)
if _v2_proof_inverse != _v2_proof_raw:
    raise ValueError('Whole SR V1 scalar/export proof inverse')
ast.parse(_v2_proof_source)
exec(compile(_v2_proof_source, __file__ + ':whole_frozen_SRV1_proof_inverse', 'exec'), globals())

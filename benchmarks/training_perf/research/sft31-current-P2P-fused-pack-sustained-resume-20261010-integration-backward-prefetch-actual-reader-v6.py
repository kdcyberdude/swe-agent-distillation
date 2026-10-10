"""Default-off original-six reverse-prefetch source/runtime/finite successor."""
import ast
import builtins
import hashlib
from pathlib import Path
import sys
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
READY = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
BASE = H / (READY + 'actual-reader-v4.py')
BASE_SHA = 'd986d2c456642c0efd74b9a38c626009a1417ad2ecae80ebe721275afd3e3447'
WORKER_SHA = 'eb5900c9518fece7fefff3596051ee1c7da4af59bf36dbccd9ebeef3bbd69251'
CONTROLLER_SHA = '989597720e844ef978034747941a242c84cad837fd4ba3b1cc89608d74442584'
PREP_SHA = '8bc1bf172fbe68303d345c316f3fc1e9ebc309254b40c7c50b2871496fa2357b'
ROOT_HELPER = dict(path=str(H / (PREFIX + 'root-admit-v6.py')), bytes=4970,
    sha256='78e7be2ddbd4fd5d20f852f6fce50c11b7591c03232550a81b425d858a5e2cb1')
TP = 'sft31-current-ten-minute-sustained-resume-20261010-'
LEASE = dict(path=str(H / 'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),
    bytes=25120, sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181')
STATE = dict(path=str(H / 'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),
    bytes=24635, sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def change(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'One exact backward reader seam: ' + before[:80])
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'One exact backward reader inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Whole frozen original-six reader inverse')
    ast.parse(changed)
    return changed


def root_review_contract(review, meta):
    required = {'GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed',
        'root_authorized_after_C0', 'leases_released', 'cost', 'job_label', 'reader',
        'lease_provider', 'state_descriptor_provider'}
    require(type(review) is dict and required <= set(review), 'Complete root review before source/runtime/finite phases')
    for name, ref in (('lease_provider', LEASE), ('state_descriptor_provider', STATE)):
        require(review[name] == ref, 'Exact inherited root provider: ' + name)
        meta.pinned(ref)


def prepared_workload(meta, reader):
    prior = meta.read(H / (READY + 'prepare-integration-v4.json'),
        {'sha256': '45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'})
    current = meta.read(H / (PREFIX + 'prepare-integration-v6.json'), {'sha256': PREP_SHA})
    permitted = {'schema', 'prepared_utc', 'job_label', 'source_check', 'source_preparation_verification',
        'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema',
        'declared_earned_field_changes', 'expected_dynamic_counts', 'two_buffer_prefetch', 'layer_sharded_binding'}
    require(set(current) == set(prior) | {'backward_prefetch_prerequisites'}
        and all(current[key] == value for key, value in prior.items() if key not in permitted),
        'Every unearned Ready V4 math/corpus/objective/mount/cap field remains exact')
    require(current['two_buffer_prefetch'] == {**prior['two_buffer_prefetch'],
            'phase': 'forward_and_backward', 'phases': ['forward', 'backward'], 'backward_prefetch': True}
        and current['layer_sharded_binding'] == {**prior['layer_sharded_binding'], 'backward_prefetch': True}
        and set(current['declared_earned_field_changes']) == set(prior['declared_earned_field_changes'])
            | {'backward_prefetch_prerequisites', 'layer_sharded_binding'}
        and current['expected_dynamic_counts'] == reader.training_counts(6), 'Only exact earned reverse transitions/counts')
    refs = current['backward_prefetch_prerequisites']
    require(set(refs) == {'component_source_proof', 'component_independent_review',
        'ready_V4_source_proof', 'ready_V4_independent_review'}, 'Exact four frozen reverse prerequisites')
    for name, ref in refs.items():
        evidence = meta.pinned(ref)
        require(evidence['passed' if name.endswith('source_proof') else 'source_review_passed'],
            'Frozen reverse prerequisite passed: ' + name)


def backward_source(source):
    seams = [
        ('sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4',
         'sft31_current_P2P_fused_pack_integration_backward_prefetch_resume_20261010_v6'),
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'",
         "TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')", "original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))", "runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ("    prefetch_namespace = {**helpers.__dict__, 'CAP': CAP}",
         "    prefetch = helpers.replace(prefetch, [\n"
         "        ('and record[\"forward_only\"]', 'and record[\"forward_only\"] is False and record[\"backward_prefetch\"] is True'),\n"
         "        ('record[\"Work_wait_returned\"] == 413', 'record[\"Work_wait_returned\"] == 826'),\n"
         "        ('visit,layer,False)', 'visit,layer,True)'),\n"
         "        ('sum(r[\"async\"] for r in ledger) == 413', 'sum(r[\"async\"] for r in ledger) == 826'),\n"
         "        ('\"async_gathers\":413,\"synchronous_gathers\":414', '\"async_gathers\":826,\"synchronous_gathers\":1')])\n"
         "    prefetch_namespace = {**helpers.__dict__, 'CAP': CAP}"),
        ("row['layer']['slot_epochs_at_close'] == [617, 210]", "row['layer']['slot_epochs_at_close'] == [414, 413]"),
        ("    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)",
         "    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)\n    _root_review_contract(review, meta)"),
        ("    meta.pinned(helper)", "    require(helper == _root_helper, 'Exact reviewed CPU admission-helper bytes/SHA')\n    meta.pinned(helper)"),
        ("    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')",
         "    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')\n    require(root_source['backward_prefetch_prerequisites'] == plan['backward_prefetch_prerequisites'] == plan['root_source_admission']['backward_prefetch_prerequisites'], 'Exact root review/AP reverse prerequisites')"),
        ("        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'):",
         "        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py',\n        'sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-binding-v1.py',\n        'sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-candidate-v1.py'):"),
        ('    def read(self, path, expected=None):\n        result = original_read',
         '    def read(self, path, expected=None):\n        if str(Path(path).resolve()) not in self.values:\n            size = Path(path).stat().st_size\n            require(self.bytes + size + _provider_bytes <= COST["metadata_source_bytes"], "Metadata/provider budget before read")\n            require(self.bytes + size + _provider_bytes + getattr(self, "source_bytes", 0) <= COST["source_meta_bytes"], "Source/metadata/provider budget before read")\n        result = original_read'),
    ]
    for line in source.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:
            seams.append((line, line.replace('worker-v4.py', 'worker-v6.py').replace('controller-v4.py', 'controller-v6.py')))
    for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE'):
        line = next(line for line in source.splitlines() if line.startswith(name + ' = H / (PREFIX +'))
        seams.append((line, line.replace('-v4.json', '-v6.json')))
    seams.extend((('root-admit-v4.py', 'root-admit-v6.py'), ('prepare-{mode}-v4.json', 'prepare-{mode}-v6.json')))
    return change(source, seams)


def load():
    raw = BASE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASE_SHA, 'Frozen Ready V4 original-six reader')
    provider = ModuleType('private_ready_original6_backward_reader')
    provider.__file__ = str(BASE)
    exec(compile(raw, str(BASE), 'exec'), vars(provider))
    provider.PREFIX, provider.WORKER_SHA, provider.CONTROLLER_SHA = PREFIX, WORKER_SHA, CONTROLLER_SHA
    saved = []
    def compose(source, filename, *args, **kwargs):
        if filename.endswith(':frozen_original6_reader_inverse'):
            source = backward_source(source)
            saved.append(source)
        return builtins.compile(source, filename, *args, **kwargs)
    provider.compile = compose
    provider.__file__ = str(Path(__file__).resolve())
    provider._scope_prepared_workload = lambda meta: prepared_workload(meta, reader)
    reader = provider.load()
    require(len(saved) == 1, 'One original-six reader construction')
    reader._composed_source = saved[0]
    reader._provider_bytes += len(raw)
    reader._root_review_contract, reader._root_helper = root_review_contract, ROOT_HELPER
    def runtime_compile(source, filename, *args, **kwargs):
        if filename.endswith(':whole_TP_runtime_inverse'):
            source = change(source, [("==2*expected['gathers']", "==2*expected['gathers']+N+1")])
        return builtins.compile(source, filename, *args, **kwargs)
    reader.compile = runtime_compile
    return reader, provider


def main():
    if '--run' not in sys.argv:
        print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}')
        return
    reader, provider = load()
    node = next(n for n in ast.parse(provider._scope_source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    source = change(ast.get_source_segment(provider._scope_source, node), [
        ('actual-finite-gate-v4.json', 'actual-finite-gate-v6.json'),
        ('ready_fixed_original6_reader_failure_v4', 'backward_prefetch_original6_reader_failure_v6')])
    namespace = {**vars(provider), 'load': lambda: reader, 'FAILURE': H / (PREFIX + 'actual-reader-failure-v6.json')}
    exec(compile(source, __file__ + ':whole_retained_failure_wrapper_inverse', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()

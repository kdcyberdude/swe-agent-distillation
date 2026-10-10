"""Default-off runtime/finite continuation; reuse the pinned completed source pass."""
import ast
import builtins
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
BASE = H / (PREFIX + 'actual-reader-v4.py')
BASE_SHA = 'd986d2c456642c0efd74b9a38c626009a1417ad2ecae80ebe721275afd3e3447'
TP = 'sft31-current-ten-minute-sustained-resume-20261010-'
TP_V5_SHA = 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'
LEASE_PROVIDER = dict(path=str(H / 'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),
    bytes=25120, sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181')
STATE_PROVIDER = dict(path=str(H / 'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),
    bytes=24635, sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')
REUSE = {
    'root_continuation_decision': dict(path=str(H / (PREFIX + 'root-reader-continuation-decision-v1.json')),
        bytes=1825, sha256='0c72a226ba2018f892b09b9b33c55a9460da444c9e54b941413953cf3a7c106c'),
    'reused_source_archive_closure': dict(path=str(H / (PREFIX + 'actual-source-closure-v4.json')),
        bytes=343262, sha256='9be0567e1eeb315edbb3f27c50d3b92ad7a8272a14ad3acb976ca8625a5c7aa9'),
    'previous_failed_reader_review': dict(path=str(H / (PREFIX + 'root-actual-reader-review-v4.json')),
        bytes=5803, sha256='f314bb58c1181935dbb5612713ea1ab9e498b3c35f26b95e19e271604e1e18a8'),
    'previous_failed_reader_receipt': dict(path=str(H / (PREFIX + 'actual-reader-failure-v4.json')),
        bytes=392, sha256='847fa5ab6c9875b863039fe5d24321ce892d282363232f6872d737394f6390da'),
    'successful_C0': dict(path=str(H.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4/receipt.json'),
        bytes=1038, sha256='c367c57294f508064ccb66e45dda68fd9eb73a23de753fc623997346c750cd15'),
    'GPU_AP': dict(path=str(H / (PREFIX + 'admitted-integration-v4.json')),
        bytes=219185, sha256='71f0204fb3a6502c8bf85f60945ab66d2b67bd9acc19ec20814863d30a1d3066'),
    'GPU_MF': dict(path=str(H / (PREFIX + 'queue-manifest-integration-v4.json')),
        bytes=129813, sha256='097ab8821b83dedd5618bf30d5c273c4c18f035fa6ff93785fd6e728afa99526'),
    'GPU_source_admission': dict(path=str(H / (PREFIX + 'root-actual-admission-v4.json')),
        bytes=1837, sha256='d8447e007c7f628efe9c0efeceb1c47ad90e692425b023d486fbb9cf4e64e5f7'),
}
HISTORICAL_SOURCE = dict(current_bytes=44615146, archive_bytes=44578624,
    logical_hash_read_bytes=89193770, source_count=601)
INITIAL_BEFORE = "    require(len(perrank)==6 and len(set(initials))==1,'Common actual initial220 all6')"
INITIAL_AFTER = "    require(len(perrank)==6 and initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']],'Allsix rank-specific initial220 shards exactly match corresponding retained control ranks')"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def change(source, seams):
    result = source
    for before, after in seams:
        require(result.count(before) == 1, 'One exact continuation seam: ' + before[:80])
        result = result.replace(before, after, 1)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'One exact continuation inverse seam')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Whole frozen original-six V4 reader inverse')
    ast.parse(result)
    return result


def frozen_provider():
    raw = BASE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASE_SHA, 'Frozen failed-stage original-six V4 reader')
    provider = ModuleType('private_original6_V4_continuation_provider')
    provider.__file__ = str(BASE)
    exec(compile(raw, str(BASE), 'exec'), vars(provider))
    return provider, raw


def review_contract(meta, review):
    required = {'source_review_passed', 'root_authorized_after_C0', 'leases_released',
        'cost', 'job_label', 'reader', 'lease_provider', 'state_descriptor_provider', *REUSE}
    require(required <= set(review), 'Complete outer and inherited TP runtime review contract')
    require(all(review[key] == value for key, value in REUSE.items())
        and review['lease_provider'] == LEASE_PROVIDER and review['state_descriptor_provider'] == STATE_PROVIDER,
        'Exact prior source/failure/C0/AP/MF/admission and inherited provider pins')
    previous = meta.pinned(REUSE['previous_failed_reader_review'])
    failure = meta.pinned(REUSE['previous_failed_reader_receipt'])
    decision = meta.pinned(REUSE['root_continuation_decision'])
    require(decision['schema'] == 'root_original6_reader_failure_continuation_decision_v1'
        and decision['successful_C0'] is True and decision['finite_payload_read_calls'] == 0
        and decision['source_archive_closed'] == REUSE['reused_source_archive_closure']
        and decision['failed_reader'] == REUSE['previous_failed_reader_receipt']
        and decision['qualification'] == 'ALL_HELD', 'Root retained traceback proves zero prior finite calls')
    require(previous['reader'] == dict(path=str(BASE), bytes=2573, sha256=BASE_SHA)
        and all(previous[key] == REUSE[key] for key in ('successful_C0', 'GPU_AP', 'GPU_MF', 'GPU_source_admission'))
        and failure['passed'] is False and failure['exception_type'] == 'KeyError'
        and failure['exception'] == "'lease_provider'" and failure['retained_finite_gate'] is None,
        'Pinned V4 failure after verified source export and before runtime/finite completion')
    require(not any((H / (PREFIX + name)).exists() for name in (
        'actual-runtime-closure-v4.json', 'actual-finite-gate-v4.json', 'actual-finite-closure-v4.json')),
        'No previous completed runtime or finite pass; preserve all V4 evidence')


def source_reuse(reader, meta, review, plan, manifest):
    archive = meta.pinned(REUSE['reused_source_archive_closure'])
    registry = hashlib.sha256(json.dumps(manifest['source_sha256'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    require(archive['schema'] == 'root_actual_training_source_archive_closure_v1'
        and archive['passed'] and archive['current_and_archived_sources_closed']
        and archive['AP'] == review['GPU_AP'] and archive['MF'] == review['GPU_MF']
        and archive['actual_receipt'] == review['successful_C0']
        and archive['job_label'] == plan['job_label'] and archive['source_registry_sha256'] == registry
        and archive['source_count'] == len(manifest['source_sha256'])
        and archive['executed_training_source_sha256'] == plan['source_check']['executed_training_source_sha256']
        and all(archive[key] == value for key, value in HISTORICAL_SOURCE.items()),
        'Exact prior source/archive closure, registry and historical read accounting')
    meta.source_bytes = 0
    reader.compact(reader.SOURCE, dict(schema='verified_prior_source_archive_reuse_v5', passed=True,
        reused_source_archive_closure=REUSE['reused_source_archive_closure'],
        previous_failed_reader_review=REUSE['previous_failed_reader_review'],
        previous_failed_reader_receipt=REUSE['previous_failed_reader_receipt'],
        root_continuation_decision=REUSE['root_continuation_decision'],
        successful_C0=REUSE['successful_C0'], AP=review['GPU_AP'], MF=review['GPU_MF'],
        historical_completed_source_pass=HISTORICAL_SOURCE, current_source_registry_or_archive_rehash_bytes=0,
        scope='Pinned metadata reuse only; historical bytes remain attributed to the completed V4 source pass.'), 32768)
    return REUSE['reused_source_archive_closure']


def continuation_source(source):
    start = source.index('    archive = source_close(review, meta, plan, manifest, JOB, receipt)')
    end = source.index('    bound = {**review,', start)
    seams = [(source[start:end],
        '    archive_pin = _source_reuse(meta, review, plan, manifest)\n'),
        ('source_registry_or_archive_rehash_bytes=meta.source_pass.bytes,',
         'source_registry_or_archive_rehash_bytes=0, reused_prior_source_archive_logical_bytes=89193770,'),
        ("    meta.pinned(review['reader'])", "    meta.pinned(review['reader'])\n    _review_contract(meta, review)")]
    for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE'):
        line = next(line for line in source.splitlines() if line.startswith(name + ' = H / (PREFIX +'))
        after = line.replace('-v4.json', '-v5.json')
        if name == 'SOURCE':
            after = after.replace('actual-source-closure-v5.json', 'actual-source-reuse-v5.json')
        seams.append((line, after))
    return change(source, seams)


def load():
    provider, raw = frozen_provider()
    tp4 = (H / (TP + 'runtime-reader-v4.py')).read_bytes()
    tp5 = (H / (TP + 'runtime-reader-v5.py')).read_bytes()
    require(hashlib.sha256(tp4).hexdigest() == '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'
        and hashlib.sha256(tp5).hexdigest() == TP_V5_SHA
        and change(tp4.decode(), [(INITIAL_BEFORE, INITIAL_AFTER)]) == tp5.decode(),
        'Canonical frozen TPv5 whole-source rank-specific initial-map correction')
    saved = []
    def compile_source(source, filename, *args, **kwargs):
        if filename.endswith(':frozen_original6_reader_inverse'):
            source = continuation_source(source)
            saved.append(source)
        return builtins.compile(source, filename, *args, **kwargs)
    provider.compile = compile_source
    provider.__file__ = str(Path(__file__).resolve())
    reader = provider.load()
    require(len(saved) == 1, 'One continuation construction source')
    reader._composed_source = saved[0]
    reader._provider_bytes += len(raw) + len(tp4) + len(tp5)
    reader.COST = {**reader.COST, 'source_archive_bytes': 0, 'source_meta_bytes': 32 * 2**20}
    reader._review_contract = review_contract
    reader._source_reuse = lambda meta, review, plan, manifest: source_reuse(reader, meta, review, plan, manifest)
    def compile_runtime(source, filename, *args, **kwargs):
        if filename.endswith(':whole_TP_runtime_inverse'):
            source = change(source, [(INITIAL_BEFORE, INITIAL_AFTER)])
            reader._corrected_runtime_source = source
        return builtins.compile(source, filename, *args, **kwargs)
    reader.compile = compile_runtime
    return reader


def main():
    if '--run' not in sys.argv:
        print('{"default_off":true,"payload_bytes":0,"GPU_calls":0,"archive_rehash_bytes":0}')
        return
    provider, _ = frozen_provider()
    node = next(n for n in ast.parse(provider._scope_source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    source = ast.get_source_segment(provider._scope_source, node)
    source = change(source, [('actual-finite-gate-v4.json', 'actual-finite-gate-v5.json'),
        ('ready_fixed_original6_reader_failure_v4', 'ready_fixed_original6_continuation_failure_v5')])
    namespace = {**vars(provider), 'load': load,
        'FAILURE': H / (PREFIX + 'actual-reader-failure-v5.json')}
    exec(compile(source, __file__ + ':whole_frozen_failure_wrapper_inverse', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()

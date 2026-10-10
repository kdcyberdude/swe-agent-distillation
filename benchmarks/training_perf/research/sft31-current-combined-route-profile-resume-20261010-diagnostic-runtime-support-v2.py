"""V4 metadata-stage successor; independent trace hashes remain decoder-held."""
import ast
import hashlib
from pathlib import Path

_h2 = Path(__file__).resolve().parent
_p2 = 'sft31-current-combined-route-profile-resume-20261010-'
_old2 = _h2 / (_p2 + 'diagnostic-runtime-support-v1.py')
_raw2 = _old2.read_bytes()
if hashlib.sha256(_raw2).hexdigest() != '4d0ea8679621b7fdb7a48b30a6acaba7878befe0dd3191645de0d7ac1b95412e':
    raise ValueError('Frozen held V1 source control')
_original2 = _raw2.decode()
_refs2 = {
    'GPU_AP': dict(path=str(_h2 / (_p2 + 'admitted-integration-v4.json')), bytes=350877,
        sha256='6751ce8db7d377e1a1271aec7a90c40b48fcf6165998c0820c16e3c9ed8e8620'),
    'GPU_MF': dict(path=str(_h2 / (_p2 + 'queue-manifest-integration-v4.json')), bytes=138232,
        sha256='197a6fac9bc02c8ce989b2cfdb8fa73c73367b00c5f02fe7e25eaf82307a5016'),
    'GPU_source_admission': dict(path=str(_h2 / (_p2 + 'root-actual-admission-v4.json')), bytes=1716,
        sha256='33c9caebfac3b1e7090e169fbd6c3e7ea324ca1eb4568d8d423b2b44452a80ed'),
    'source_review': dict(path=str(_h2 / (_p2 + 'root-source-review-v4.json')), bytes=141612,
        sha256='56fc2eee0bba8854c9b1b9b828a2b31c6c72032abcbc42eb1c8cc06b1ec8eeb9')}
_ref_node2 = next(node for node in ast.parse(_original2).body if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == 'ADMITTED_REFS' for target in node.targets))
_ref_source2 = ast.get_source_segment(_original2, _ref_node2)
_entry2 = 'if __name__ == \'__main__\': main()'
_changes2 = [
    ('168649915e990a9dc82430f74e0aff36fabae5893252a8ffce2052dcd9d36531', 'd16ea98634c587d654ac936f211ab638bc70af9ddab301b5d5a61a2ac57844af'),
    ('33cde1a89a3d8eb234dddf607633457435a7b2c63e41813e3f23dd56406b3f31', 'dd8f953601ea17fed4ed97be8126f2d41bf6e3e355aaeb5e99ec04b8838abe03'),
    ('9dd38da78fca6f7dd3e3e964961e3659b3e39e6b2557039f09249c7b975057e4', 'c598ff157c31960b1bbef5b1096ce37e35154b73f48f886c40d2ff9a4a1495fa'),
    ('8223affdbe8726f869ddae2ed3e91ea11ff3a048cd924de1e1d2706dea7ddfd6', 'b5093976aad1b5785def2bf88ad8947f72abb5682b4d953828150db1213f8ec1'),
    ("ROOT_HELPER = dict(path=str(H / (PREFIX + 'root-admit-v3.py')), bytes=5094,\n    sha256='8ff357a3ffa2176ccf0cc47a93d37a371c58dd476dcd9a52164549623a81f0f6')",
     "ROOT_HELPER = dict(path=str(H / (PREFIX + 'root-admit-v4.py')), bytes=5094,\n    sha256='680f2902f0ba6d199ae0cd1536993e773b045e3c4adaf008e727433d5eb52191')"),
    (_ref_source2, 'ADMITTED_REFS = ' + repr(_refs2)),
    ('sft31_current_combined_route_profile_original6_resume_20261010_v3', 'sft31_current_combined_route_profile_original6_resume_20261010_v4'),
    ('len(plan[\'source_sha256\']) == 624', 'len(plan[\'source_sha256\']) == 640'),
    ('Exact current V3 admitted complete registry and compiled diagnostic source', 'Exact current V4 admitted complete registry and compiled diagnostic source'),
    ('Exact actual V3 admitted AP/MF/source/review pins', 'Exact actual V4 admitted AP/MF/source/review pins'),
    ("schema='combined_profile_original6_runtime_support_v1', passed=True,",
     "schema='combined_profile_original6_runtime_support_v1', passed=True, metadata_stage=True, raw_trace_independent_hash=False,"),
    ("schema='combined_profile_original6_runtime_closure_v1',", "schema='combined_profile_original6_runtime_closure_v2', metadata_stage=True, raw_trace_independent_hash=False,"),
    (_entry2, '# Physical entry is deferred until the metadata-stage adapters are installed.')]
for _name2 in ('diagnostic-source-closure', 'diagnostic-runtime-closure', 'diagnostic-runtime-support',
    'diagnostic-runtime-support-failure', 'root-actual-diagnostic-support-review'):
    _changes2.append((_name2 + '-v1.json', _name2 + '-v2.json'))
_line_changes2 = {}
for _before2, _after2 in (
    ("prepare-integration-v3.json", "prepare-integration-v4.json"),
    ("'prepare-{mode}-v3.json'", "'prepare-{mode}-v4.json'"),
    ("worker-v3.py", "worker-v4.py"), ("controller-v3.py", "controller-v4.py"),
    ("root-admit-v3.py", "root-admit-v4.py")):
    # Each occurrence belongs to this profiler family; inherited TP worker-v3 is inside untouched provider source.
    for _line2 in _original2.splitlines():
        if _before2 in _line2 and _line2 not in _ref_source2 and not _line2.startswith('ROOT_HELPER'):
            _line_changes2[_line2] = _line_changes2.get(_line2, _line2).replace(_before2, _after2)
_changes2 += list(_line_changes2.items())
_source2 = _original2
for _before2, _after2 in _changes2:
    if _source2.count(_before2) != 1: raise ValueError('One exact support2 identity/stage seam: ' + _before2[:100])
    _source2 = _source2.replace(_before2, _after2, 1)
_inverse2 = _source2
for _before2, _after2 in reversed(_changes2):
    if _inverse2.count(_after2) != 1: raise ValueError('One exact support2 source inverse')
    _inverse2 = _inverse2.replace(_after2, _before2, 1)
if _inverse2 != _original2: raise ValueError('Whole held support1 identity/stage inverse')
exec(compile(_source2, __file__ + ':whole_held_support1_identity_stage_inverse', 'exec'), globals())
_load2 = load
_close2 = support_close


def metadata_profile_verifier(reader, controller, worker):
    path = H / (PREFIX + 'controller-v2.py')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == '7da637be6cadf5643c0ca4616e5e0256382adf4f4573a848e6ae66dbfaab577f',
        'Exact frozen inherited profiler verifier source')
    reader._provider_bytes += len(raw)
    original = reader.definition(raw.decode(), 'verify_profile')
    actual_code = controller['verify_profile'].__code__
    frozen_code = compile(original, str(path), 'exec').co_consts[0]
    def represented_code(code):
        return (code.co_code, code.co_names, code.co_varnames,
            tuple(represented_code(value) if isinstance(value, type(code)) else value for value in code.co_consts))
    require(represented_code(actual_code) == represented_code(frozen_code),
        'Actual selected profile verifier matches frozen definition')
    before = "and ledger['trace_sha256']==worker.sha(trace) and len(ledger['calls'])<=worker.CALL_CAP"
    after = "and isinstance(ledger['trace_sha256'],str) and len(ledger['trace_sha256'])==64\n            and all(char in '0123456789abcdef' for char in ledger['trace_sha256']) and len(ledger['calls'])<=worker.CALL_CAP"
    source = change(original, [(before, after),
        ("'Actual all-rank source scopes, quota/hash and observer cleanup'",
         "'Actual profile metadata/stat/source/cleanup; independent raw SHA held for decoder'")])
    namespace = {**controller, 'worker': worker}
    exec(compile(source, __file__ + ':exact_explicit_profile_metadata_phase_inverse', 'exec'), namespace)
    reader._original_profile_verifier_source = original
    reader._metadata_profile_verifier_source = source
    return namespace['verify_profile']


def load():
    reader, runtime, helpers, source_close, controller, worker = _load2()
    reader._provider_bytes += len(_raw2)
    for name in ('ARTIFACT_CAP', 'TRACE_CAP', 'CALL_CAP'):
        setattr(worker, name, getattr(reader.profile_worker, name))
    require((worker.ARTIFACT_CAP, worker.TRACE_CAP, worker.CALL_CAP) == (128 * 2**20, 64 * 2**20, 16384)
        and not hasattr(worker, 'sha'), 'Exact frozen caps and zero raw-hash capability in metadata worker')
    profile_verifier = metadata_profile_verifier(reader, controller, worker)
    reader._metadata_profile_verifier = profile_verifier
    original = reader.close
    missing = object()
    def close(*args):
        saved = {key: getattr(worker, key, missing) for key in ('read', 'write')}
        saved_profile_verifier = controller['verify_profile']
        try:
            controller['verify_profile'] = profile_verifier
            return original(*args)
        finally:
            controller['verify_profile'] = saved_profile_verifier
            for key, value in saved.items():
                if value is missing:
                    if hasattr(worker, key): delattr(worker, key)
                else: setattr(worker, key, value)
    reader.close = close
    return reader, runtime, helpers, source_close, controller, worker


if __name__ == '__main__': main()

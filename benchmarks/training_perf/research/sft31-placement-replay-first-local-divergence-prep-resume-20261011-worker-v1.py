"""Default-off repaired Adam1 worker; targeted observer replaces all-gradient capture."""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
_OLD_PREFIX = 'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-'
_NEW_PREFIX = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'
_provider = HERE/(_OLD_PREFIX+'worker-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '0978694a0eb7da62b97acec771347dafc85b36046d2954798b8b4f59ef99a359':
    raise ValueError('Exact actually successful endpoint recovery worker')
_private = {'__name__': 'first_local_frozen_source', '__file__': str(_provider)}
exec(compile(_raw, str(_provider), 'exec'), _private)
_original = _private['_compiled']
_tree = ast.parse(_original)
_main = _tree.body[-1]
if not isinstance(_main, ast.If) or ast.unparse(_main.test) != "__name__ == '__main__'":
    raise ValueError('One exact delayed native main')
_main_block = ast.get_source_segment(_original, _main)
_old_cost = ast.get_source_segment(_original, next(n for n in _tree.body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'COST' for t in n.targets)))
_new_cost = """COST = dict(GPUs=list(range(6)), CPU_threads=24, worker_threads=4,
    RAM_bytes=180 * 2**30, arm_seconds_max=300,
    observer_clone_bytes_per_arm=279289856, artifact_bytes_per_arm=384 * 2**20,
    source_metadata_bytes=128 * 2**20, metadata_bytes=32 * 2**20,
    metadata_single_bytes=2 * 2**20)"""
_changes = ((_OLD_PREFIX, _NEW_PREFIX),
    ("PREFIX = 'sft31-placement-replay-numerical-capture-next-resume-20261011-'", "PREFIX = '"+_NEW_PREFIX+"'"),
    ("capture_module = load(HERE / (PREFIX + 'capture-v2.py'), 'private_incoming_capture')",
     "capture_module = load(HERE / (PREFIX + 'observer-v1.py'), 'private_first_local_observer')"),
    (_old_cost, _new_cost), (_main_block, '# Native main delayed until targeted source callbacks are installed.'))
_source = _original
for _before, _after in _changes:
    if _source.count(_before) < 1 or _after in _source:
        raise ValueError('Exact observer worker identity/provider/cost seam')
    _source = _source.replace(_before, _after)
_inverse = _source
for _before, _after in reversed(_changes):
    _inverse = _inverse.replace(_after, _before)
if _inverse != _original:
    raise ValueError('Whole repaired endpoint worker inverse')
exec(compile(_source, __file__+':targeted_observer_provider_inverse', 'exec'), globals())
_native_tensor_source = capture_tensor_source

def capture_tensor_source(source):
    observer = load(HERE/(PREFIX+'observer-v1.py'), 'first_local_source_phase_binding')
    return observer.phase_source(_native_tensor_source(source))

if __name__ == '__main__':
    main()

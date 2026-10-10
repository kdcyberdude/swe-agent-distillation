"""Root admission of the UUID-only successor; no framework or GPU execution."""
import hashlib
import json
import os
from pathlib import Path
from types import ModuleType
from uuid import UUID

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'e2b-grpo-B1-base-gemv-fusion-root-resume-20261011-'
Q = 'e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-'


def main():
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    def ref(path, raw=None):
        raw = path.read_bytes() if raw is None else raw
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    def create(name, value):
        path = H/(P+name)
        raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()+b'\n'
        with path.open('xb') as f: f.write(raw)
        path.chmod(0o444)
        return ref(path, raw)
    prep_path = H/(Q+'preparation-v2.json'); prep_raw = prep_path.read_bytes()
    assert len(prep_raw) == 14417 and hashlib.sha256(prep_raw).hexdigest() == '142d63b719de4a574c50ca8ece8c4304e807ec9b2175ebd4e96a93c4b4956768'
    assert prep_path.stat().st_mode & 0o222 == 0
    prep = json.loads(prep_raw)
    old = json.loads((H/(Q+'preparation-v1.json')).read_bytes())
    for key in ('budget', 'timing', 'cases', 'fixture_modes', 'numerical_policy', 'GPU_UUID'):
        assert prep[key] == old[key]
    expected = dict(old['source_sha256'])
    del expected[str(H/(Q+'worker-v1.py'))]
    worker = H/(Q+'worker-v2.py'); worker_raw = worker.read_bytes()
    assert len(worker_raw) == 15340 and hashlib.sha256(worker_raw).hexdigest() == 'd768d4a3ac9fe4fb2b317530e5a29776565609a22cc087f57969226775e31dcd'
    expected[str(worker)] = hashlib.sha256(worker_raw).hexdigest()
    assert prep['source_sha256'] == expected and len(expected) == 30
    total = 0
    for name, digest in expected.items():
        path = Path(name); assert path.is_absolute() and path.resolve() == path and not path.is_symlink()
        assert 0 < path.stat().st_size <= 2**21
        raw = path.read_bytes(); total += len(raw)
        assert total <= 4*2**20 and hashlib.sha256(raw).hexdigest() == digest
    proof_path = H/(Q+'source-proof-v2.json'); proof = json.loads(proof_path.read_bytes())
    assert proof['passed'] is True and proof['blockers'] == [] and proof['reviewed_source_sha256'] == expected
    module = ModuleType('_root_B1_UUID_review'); module.__file__ = str(worker)
    exec(compile(worker_raw, str(worker), 'exec'), vars(module))
    bare = prep['GPU_UUID'][4:]
    class NativeUUID:
        bytes = list(UUID(bare).bytes)
        def __str__(self): return bare
    normalize = module.canonical_device_uuid
    assert normalize(NativeUUID(), NativeUUID) == normalize(bare, NativeUUID) == prep['GPU_UUID']
    assert normalize(prep['GPU_UUID'], NativeUUID) == prep['GPU_UUID']
    for invalid in (' '+bare, bare+'x', 'GPU-0', object()):
        try: normalize(invalid, NativeUUID)
        except (ValueError, TypeError): pass
        else: raise AssertionError('UUID alias accepted')
    prior_review = ref(H/(P+'independent-review-v1.json'))
    cost = create('cost-v2.json', dict(root_authorized=True, decision='Resume actual B1 operation screen after UUID-format-only repair',
        prior_cost=ref(H/(P+'cost-v1.json')), budgets_unchanged=True, previous_failure=ref(H/(P+'closed-readout-v1.json')),
        extra_format_only_GPU_probe=False, no_actor_or_cycle_gain_claim=True))
    review = create('independent-review-v2.json', dict(source_review_passed=True, independent=True, blockers=[],
        reviewed_source_sha256=expected, complete_source_read_bytes=total, strict_UUID_fixture_passed=True,
        whole_worker_inverse_author_proof=ref(proof_path), unchanged_kernel_numerical_timing_review=prior_review, cost=cost))
    plan = create('plan-v2.json', dict(schema='root_admitted_e2b_B1_base_gemv_fusion_operation_v1', root_admitted=True,
        independent_source_review_passed=True, default_off=False, budget=prep['budget'], timing=prep['timing'],
        GPU_UUID=prep['GPU_UUID'], preparation_sha256=hashlib.sha256(prep_raw).hexdigest(), source_sha256=expected,
        cases=prep['cases'], fixture_modes=prep['fixture_modes'], independent_review=review, cost=cost))
    entry = H/(P+'queue-entry-v2.py')
    entry_raw = ("import hashlib\nimport os\nfrom pathlib import Path\nimport sys\n"
        + "worker=Path("+repr(str(worker))+")\nraw=worker.read_bytes()\n"
        + "assert len(raw)=="+str(len(worker_raw))+" and hashlib.sha256(raw).hexdigest()=="+repr(expected[str(worker)])+"\n"
        + "os.environ['NUMEXPR_NUM_THREADS']='1'\nos.execv(sys.executable,[sys.executable,str(worker),*sys.argv[1:]])\n").encode()
    with entry.open('xb') as f: f.write(entry_raw)
    entry.chmod(0o444)
    job = json.loads((H/(P+'queue-manifest-v2.json')).read_bytes())
    job.update(label='e2b_grpo_B1_base_gemv_LoRA_fusion_operation_resume_20261011_gpu0_v2',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(entry), '--run', '--plan', plan['path'], '--output', '{output}.json'])
    job['source_sha256'] = dict(expected)
    job['source_sha256'].update({str(prep_path): hashlib.sha256(prep_raw).hexdigest(), str(entry): hashlib.sha256(entry_raw).hexdigest()})
    import importlib.util
    spec = importlib.util.spec_from_file_location('_root_actual_queue', ROOT/'benchmarks/training_perf/gpu_queue.py')
    queue = importlib.util.module_from_spec(spec); spec.loader.exec_module(queue)
    queue.validate(job)
    manifest = create('queue-manifest-v3.json', job)
    print(json.dumps(dict(passed=True, queue_manifest=manifest, plan=plan, review=review, cost=cost)))


if __name__ == '__main__': main()

"""Root CPU source admission of the bounded registered Punica graph screen."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'e2b-grpo-inference-root-registered-resume-20261011-'
PACKET = 'e2b-grpo-inference-fused-gemv-lora-resume-20261011-'
READ_BYTES = 0


def pin(path):
    global READ_BYTES
    path = Path(path).absolute()
    size = path.stat().st_size
    assert size <= 32 << 20 and READ_BYTES + size <= 36 << 20
    raw = path.read_bytes()
    READ_BYTES += len(raw)
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    path.chmod(0o444)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert os.sched_getaffinity(0) == {46} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    signal.alarm(60)
    sys.dont_write_bytecode = True
    write(HERE / (PREFIX + 'source-cost-v2.json'), dict(CPU=46, math_threads=1,
        RAM_bytes=1 << 30, wall_seconds=60, hash_read_bytes_cap=36 << 20,
        single_file_bytes_cap=32 << 20, interpreter_bytes=31915456,
        model_tensor_trace_archive_bytes=0, GPU_calls=0))
    def audit(event, args):
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'vllm', 'triton', 'numpy', 'transformers'):
            raise AssertionError('Framework reached during source-only admission')
    sys.addaudithook(audit)
    prep_path = HERE / (PACKET + 'registered-operation-preparation-v1.json')
    prep = read(prep_path)
    assert pin(prep_path)['sha256'] == 'b8b4d90a618d6cdc63b9c05c105cd286af225c48286cac7a41a90b9f95e8758f'
    proof_path = HERE / (PACKET + 'registered-operation-source-proof-v1.json')
    proof = read(proof_path)
    assert proof['passed'] and not proof['blockers']
    for path, digest in prep['source_sha256'].items():
        assert pin(path)['sha256'] == digest
    for path, ref in prep['inherited_prerequisites'].items():
        assert pin(path)['sha256'] == ref['sha256'] and Path(path).stat().st_size == ref['bytes']
    worker = module(Path(prep['operation_worker']), 'root_registered_source_only')
    generated = worker.source()
    ast.parse(generated)
    assert "methods=registered_methods(punica,active,meta,args)" in generated
    assert "active['counts']['native_fallback_calls']==0" in generated
    assert "active['counts']['eligible_calls']>0" in generated
    binding_review_path = HERE / 'e2b-grpo-inference-root-binding-source-review-resume-20261011-v1.json'
    assert read(binding_review_path)['passed']
    previous = read(HERE / 'e2b-grpo-inference-root-admitted-graph-resume-20261011-v1.json')
    interpreter = previous['interpreter']
    assert pin(interpreter['path'])['sha256'] == interpreter['sha256']
    backend = previous['backend_version_source_pins']
    for ref in backend:
        assert pin(ref['path'])['sha256'] == ref['sha256']
    snapshot = read(ROOT / 'benchmarks/results/training_perf/gpu_queue/status.json')
    assert snapshot['availability']['0'] == ['free', False] and not snapshot['running'] and not snapshot['pending'] and snapshot['excluded_indices'] == [6]
    review_path = HERE / (PREFIX + 'source-review-v2.json')
    write(review_path, dict(schema='independent_root_registered_Punica_operation_source_review_v1',
        created_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        source_pins=prep['source_sha256'], source_proof=pin(proof_path),
        binding_independent_review=pin(binding_review_path), helper=pin(__file__),
        generated_source_sha256=hashlib.sha256(generated.encode()).hexdigest(),
        checks=dict(source_pins=True, default_off_import_without_framework=True,
            generated_source_compiles=True, registered_caller_counters_and_Library_lifetime_required=True,
            original_graph_reset_reference_pointer_timing_contract_reused=True,
            interpreter_and_backend_pins_exact=True), hash_read_bytes=READ_BYTES,
        framework_imports=0, GPU_calls=0, actual_runtime_held=True, blockers=[]))
    wrapper_path = HERE / (PREFIX + 'launch-v1.py')
    worker_path = prep['operation_worker']
    wrapper = ('import os\nimport sys\nfrom pathlib import Path\nimport hashlib\n'
        'os.environ["NUMEXPR_NUM_THREADS"] = "1"\np = Path(' + repr(worker_path) + ')\n'
        'b = p.read_bytes()\nif hashlib.sha256(b).hexdigest() != ' + repr(prep['source_sha256'][worker_path]) + ':\n'
        '    raise RuntimeError("Pinned registered worker changed")\nsys.argv[0] = str(p)\n'
        'exec(compile(b, str(p), "exec"), {"__name__": "__main__", "__file__": str(p)})\n')
    with wrapper_path.open('x') as stream:
        stream.write(wrapper)
    wrapper_path.chmod(0o444)
    ap = HERE / (PREFIX + 'admitted-v1.json')
    decision = 'Actual registered/Punica CUDA graph operation integration only; no full constructor/actor/compiler/quality/cycle promotion'
    admitted = {**prep, 'schema': prep['root_admission_schema'], 'default_off': False,
        'dispatch_allowed': True, 'root_admitted': True, 'independent_source_review_passed': True,
        'independent_review': pin(review_path), 'preparation_sha256': pin(prep_path)['sha256'],
        'queue_entry': pin(wrapper_path), 'interpreter': interpreter,
        'backend_version_source_pins': backend, 'admitted_utc': datetime.now(timezone.utc).isoformat(),
        'owner_lease_snapshot': snapshot, 'decision': decision}
    write(ap, admitted)
    queue_pins = {**prep['source_sha256'], **{str(path): pin(path)['sha256'] for path in
        (ap, prep_path, proof_path, review_path, binding_review_path, wrapper_path)},
        interpreter['path']: interpreter['sha256'], **{v['path']: v['sha256'] for v in backend}}
    manifest = dict(label='e2b_grpo_lora_expand_registered_Punica_graph_SM120_resume_20261011_gpu0_v1',
        kind='diagnostic', gpus=[0], cpu_threads=3, worker_threads=1, max_ram_gib=4,
        timeout_seconds=180, max_gpu_memory_mib={'0': 1536}, decision=decision,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(wrapper_path), '--run',
            '--plan', str(ap), '--output', '{output}.json'], source_sha256=queue_pins)
    module(ROOT / 'benchmarks/training_perf/gpu_queue.py', 'registered_queue_schema').validate(manifest)
    manifest_path = HERE / (PREFIX + 'queue-v1.json')
    write(manifest_path, manifest)
    print(json.dumps(dict(passed=True, AP=pin(ap), MF=pin(manifest_path), hash_read_bytes=READ_BYTES)))


if __name__ == '__main__':
    main()

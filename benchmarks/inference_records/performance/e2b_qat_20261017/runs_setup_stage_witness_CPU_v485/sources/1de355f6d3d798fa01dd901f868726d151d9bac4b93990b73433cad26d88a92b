"""Retain setup witnesses, independently compare nested bytecode and timing."""
import hashlib
import json
import marshal
import os
from pathlib import Path
import resource
import shutil
import statistics
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def signature(code, prefix):
    def constant(value):
        if isinstance(value, types.CodeType):
            return signature(value, prefix)
        if isinstance(value, tuple):
            return tuple(map(constant, value))
        return value
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
        code.co_nlocals, code.co_stacksize, code.co_flags, code.co_code,
        tuple(map(constant, code.co_consts)), code.co_names, code.co_varnames,
        code.co_filename.replace(str(prefix), '@ENV@'), code.co_name, code.co_qualname,
        code.co_firstlineno, code.co_linetable, code.co_exceptiontable,
        code.co_freevars, code.co_cellvars)


def retain(label, runtime, version):
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
    receipt = read(queue / 'receipt.json')
    job = read(queue / 'job.json')
    for path, digest in job['source_sha256'].items():
        assert sha(queue / 'sources' / digest) == digest, path
    target = BASE / f'runs_setup_CPU_v{version}'
    target.mkdir()
    files = []
    for source in sorted(queue.rglob('*')):
        if source.is_file():
            destination = target / source.relative_to(queue)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            files.append(dict(source=str(source), copy=str(destination), sha256=sha(source)))
    for source in sorted(runtime.glob('*.json')):
        destination = target / 'runtime' / source.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, destination)
        files.append(dict(source=str(source), copy=str(destination), sha256=sha(source)))
    return dict(version=version, receipt=receipt, source_pins_verified=len(job['source_sha256']), files=files)


if __name__ == '__main__':
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    retained = [retain(label, ARTIFACTS / runtime, version) for label, runtime, version in (
        ('e2b-private-pip-seed-witness-CPU-v393', 'venv_seed_witness_v393', 393),
        ('e2b-seeded-preload-fork-CPU-v396', 'seeded_preload_v396', 396),
        ('e2b-seeded-preload-fork-CPU-v398', 'seeded_preload_v398', 398),
        ('e2b-seeded-preload-fork-CPU-v400', 'seeded_preload_v400', 400))]
    assert [row['receipt']['exit_code'] for row in retained] == [0, 1, 1, 0]
    work = ARTIFACTS / 'venv_seed_witness_v393'
    seed = work / 'seed'
    marker = Path('lib/python3.12/site-packages/pip/_internal/__init__.py')
    paths = sorted((work / 'sandboxes').glob('*/venv'))
    native = [p for p in paths if (p / marker).stat().st_mtime_ns != (seed / marker).stat().st_mtime_ns]
    copied = [p for p in paths if p not in native]
    assert len(native) == 6 and len(copied) == 4
    gold = native[0]
    pycs = [p.relative_to(gold) for p in gold.rglob('*.pyc')]
    assert pycs
    compared = 0
    for relative in pycs:
        expected = signature(marshal.loads((gold / relative).read_bytes()[16:]),
                             '/work/' + str(gold.relative_to(work)))
        for environment in paths:
            actual = signature(marshal.loads((environment / relative).read_bytes()[16:]),
                               '/work/' + str(environment.relative_to(work)))
            assert actual == expected, (environment.name, str(relative))
            compared += 1
    witness = read(work / 'witness.json')
    timings = {row['provider']: statistics.median(row['start_seconds']) for row in witness['timings']}
    assert all(row['median'] == timings[row['provider']] for row in witness['timings'])
    preload = read(ARTIFACTS / 'seeded_preload_v400/preload_witness.json')
    assert preload['passed'] and preload['parent_threads'] == 1 and not preload['torch_imported']
    assert len(preload['children']) == 2 and all(row['passed'] and not row['torch_imported'] for row in preload['children'])
    report = dict(passed=True, source_sha256=sha(Path(__file__)), retained=retained,
        compared_environments=len(paths), bytecode_files_per_env=len(pycs), full_bytecode_comparisons=compared,
        explicit_nested_filename_line_exception_table_signature=True, median_start_seconds=timings,
        native_before_speedup=timings['native_before']/timings['seeded'],
        native_after_speedup=timings['native_after']/timings['seeded'],
        preload_witness=preload, scope='CPU setup equivalence and isolated runtime integration only. '
        'One deliberate source mutation remains preserved. No acting model, GPU or serving/quality/MFU claim.')
    with (HERE / 'closed_audit_v399.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('retained', 'scope', 'preload_witness')}))

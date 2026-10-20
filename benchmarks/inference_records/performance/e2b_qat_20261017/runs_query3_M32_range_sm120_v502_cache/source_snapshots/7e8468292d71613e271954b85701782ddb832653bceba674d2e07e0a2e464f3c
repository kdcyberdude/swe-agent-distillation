"""Derive one original-gate three-query operation without touching serving code."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query3_M32_v502_cache')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def derive(source, target, replacements):
    original = source.read_text()
    text, changes, edits = original, [], []
    for before, after in replacements:
        parts = text.split(before)
        assert len(parts) > 1, before
        result, positions = parts[0], []
        for part in parts[1:]:
            positions.append(len(result))
            result += after + part
        text = result
        edits.append((before, after, positions))
        changes.append(dict(before=before, after=after, count=len(positions)))
    inverse = text
    for before, after, positions in reversed(edits):
        for position in reversed(positions):
            assert inverse[position:position + len(after)] == after
            inverse = inverse[:position] + before + inverse[position + len(after):]
    assert inverse == original
    compile(text, str(target), 'exec')
    if target.exists():
        assert target.read_text() == text, target
    else:
        with target.open('x') as stream:
            stream.write(text)
    return dict(source=str(source), source_sha256=sha(source), target=str(target),
                target_sha256=sha(target), exact_source_inverse=True, replacements=changes)


if __name__ == '__main__':
    sys.path.insert(0, str(CODE))
    from gpu_queue import UUIDS, validate
    from inference_adk_qat_attention_probe import run
    helper = CODE / 'inference_adk_qat_query3_tile.py'
    tests = CODE / 'test_inference_adk_qat_query3_tile.py'
    worker = CODE / 'inference_adk_qat_query3_probe.py'
    proofs = [derive(CODE / 'inference_adk_qat_query5_tile.py', helper, [
        ('five-query', 'three-query'), ('query5', 'query3'),
        ('max_seqlen_q == 5', 'max_seqlen_q == 3'), ('query_count=5', 'query_count=3')])]
    proofs.append(derive(CODE / 'test_inference_adk_qat_query5_tile.py', tests, [
        ('query5', 'query3'), ('five_query', 'three_query'),
        ('max_seqlen_q == 5', 'max_seqlen_q == 3'), ('count==5', 'count==3')]))
    full_checks = '''samples={backend:call().reshape(len(query),-1).cpu() for backend,call in backends.items()}
            for backend, sample in samples.items():
                assert bool(torch.isfinite(sample).all()), (label, mode, backend)
                words = sample.view(torch.int16)
                if mode == 'eager':
                    eager_words[backend] = words.clone()
                else:
                    assert torch.equal(eager_words[backend], words), (label, backend, 'own graph/eager words')
            assert torch.cuda.max_memory_reserved() <= 12 * 2**30, 'Original12GiB operation bound' '''.rstrip()
    proofs.append(derive(CODE / 'inference_adk_qat_query5_probe.py', worker, [
        ('five-query', 'three-query'), ('five_query', 'three_query'), ('query5', 'query3'),
        ('(1,2,3,4)', '(1,2,4,5)'), ('n-59+(i%60)', 'n-61+(i%62)'),
        ('range(length-5,length)', 'range(length-3,length)'), ('[5]*contexts', '[3]*contexts'),
        ('counts=[2,5,3,2,5,3,2,5]', 'counts=[1,3,2,1,3,2,1,3]'),
        ('(5,8,512)', '(3,8,512)'), ("'finite_negative_scores',[18],[5]", "'finite_negative_scores',[18],[3]"),
        ('torch.ones((5,4096)', 'torch.ones((3,4096)'),
        ('q1/2/3/4', 'q1/2/4/5'), ('near32k_q5_contexts', 'near32k_q3_contexts'),
        ('errors,identical,measured={},{},{}', 'errors,identical,measured={},{},{}\n        eager_words={}'),
        ('samples={backend:call().reshape(len(query),-1).cpu() for backend,call in backends.items()}', full_checks),
        ('row=dict(label=label,passed=bool(passed),contexts=len(lengths),queries=len(query),',
         'row=dict(label=label,passed=bool(passed),contexts=len(lengths),queries=len(query),\n            all_full_outputs_finite=True,own_graph_eager_words_exact=True,')]))
    write(HERE / 'source_derivation.json', dict(passed=True, derivations=proofs,
        original_numerical_thresholds_unchanged=True, full_finite_and_own_graph_checks_added=True,
        original_native_kernel_source_unchanged=True, GPU_executed=False))
    env = dict(os.environ, UV_CACHE_DIR=str(RUNTIME.parent / 'pytest_bootstrap_v502_cache'))
    command = ['uv', 'run', '--offline', '--no-project', '--with', 'pytest==8.4.2',
        '--python', str(ROOT / 'benchmarks/.venv/bin/python'), 'python', '-B', '-m', 'pytest',
        '-q', str(tests), '-o', 'cache_dir=' + str(RUNTIME / 'pytest-cache')]
    process = subprocess.run(command, capture_output=True, text=True, timeout=60, env=env)
    (HERE / 'CPU_regression.log').write_text(process.stdout + process.stderr)
    process.check_returncode()
    assert '10 passed' in process.stdout
    write(HERE / 'CPU_regression.json', dict(passed=True, passed_tests=10, exit_code=0,
        command=command, log_sha256=sha(HERE / 'CPU_regression.log'),
        source_sha256={str(p): sha(p) for p in [helper, tests, worker]}, GPU_executed=False))
    controls = [BASE / 'preparation/kv_lossless_attention_v145/native_unified_attention.py',
        BASE / 'runs_full_attention_capture_v77/manifest.json',
        BASE / 'runs_full_prefix_FP64_v79/worker/represented_BF16/audit.json',
        HERE.parent / 'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/runner_terminal/measurement.json']
    controls += [Path(__file__), HERE / 'README.md', HERE / 'source_derivation.json',
                 HERE / 'CPU_regression.json', HERE / 'CPU_regression.log']
    names = ['inference_adk_qat_query3_tile.py', 'test_inference_adk_qat_query3_tile.py',
        'inference_adk_qat_query3_probe.py', 'inference_adk_qat_query5_tile.py',
        'test_inference_adk_qat_query5_tile.py', 'inference_adk_qat_query5_probe.py',
        'inference_adk_qat_prefill_reuse.py', 'inference_adk_qat_decode_probe.py',
        'inference_adk_qat_attention_probe.py', 'inference_adk_qat_attention_numeric.py',
        'inference_adk_qat_bf16_budget.py', 'inference_adk_qat_numeric.py', 'gpu_queue.py']
    pins = {str(p): sha(p) for p in [*[CODE / name for name in names], *controls]}
    commands, jobs = [], []
    for arch, gpu in [('sm120', 0), ('sm89', 2)]:
        old = read(HERE.parent / 'global_attention_full_value_v502_cache' / (arch + '_spec.json'))
        external = [Path(old['capture']) / 'manifest.json', Path(old['reference']) / 'audit.json']
        spec = dict(gpu=gpu, capture=old['capture'], reference=old['reference'],
            work=str(RUNTIME / (arch + '_work')), container='gemma-qat-query3-M32-' + arch + '-v502-cache',
            source_sha256={**pins, **{str(p): sha(p) for p in external}})
        fixture = copy.deepcopy(spec)
        fixture.update(work=str(RUNTIME / (arch + '_argv_fixture/work')),
                       container='CPU-fixture-query3-' + arch + '-v502-cache')
        def fake_run(argv, **kwargs):
            commands.append(argv)
            if argv[:2] == ['docker', 'run']:
                assert argv[argv.index('--gpus') + 1] == 'device=' + UUIDS[gpu]
                assert argv[argv.index('--cpus') + 1] == '4'
                assert argv[argv.index('--memory') + 1] == '22g'
                assert kwargs['timeout'] == 380 and '/code/' + worker.name in argv
                destination = Path(fixture['work']) / 'results'
                destination.mkdir()
                write(destination / 'results.json', dict(passed=True, GPU_UUID=UUIDS[gpu], CPU_FIXTURE_ONLY=True))
            return type('Completed', (), dict(returncode=0))()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=UUIDS[gpu]), patch('subprocess.run', side_effect=fake_run):
            run(fixture, RUNTIME / (arch + '_argv_fixture/controller'), worker_script=worker.name)
        assert commands[-1] == ['docker', 'rm', '-f', fixture['container']]
        write(HERE / (arch + '_spec.json'), spec)
        job = dict(label='adk-e2b-qat-query3-M32-' + arch + '-20261020-v502-cache',
            kind='diagnostic', gpus=[gpu], cpu_threads=4, worker_threads=4,
            max_ram_gib=24, timeout_seconds=420, max_gpu_memory_mib={str(gpu): 16384},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--spec',
                     str(HERE / (arch + '_spec.json')), '--output', '{output}'],
            source_sha256={**pins, str(HERE / (arch + '_spec.json')): sha(HERE / (arch + '_spec.json'))},
            decision=(HERE / 'README.md').read_text())
        jobs.append((arch, job))
    write(HERE / 'argv_CPU.json', dict(passed=True, actual_controller_replayed=True,
        Docker_execution_mocked=True, GPU_executed=False, commands=commands))
    for arch, job in jobs:
        job['source_sha256'][str(HERE / 'argv_CPU.json')] = sha(HERE / 'argv_CPU.json')
        validate(job)
        write(HERE / (arch + '_job.json'), job)
    print(json.dumps(dict(prepared=True, CPU_tests=10, actual_controller_paths=2,
                          queue_pins=len(jobs[0][1]['source_sha256']), GPU_admitted=False)))

"""Freeze a separate serving candidate after the native pip seed CPU witness."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
PRIOR = HERE.parent / 'mtp4_M32_query5_mem200_state14_v353'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_M32_seeded_setup16_CPU26_v395')
SEED = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/venv_seed_witness_v393/seed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    witness_root = SEED.parent
    witness = read(witness_root / 'witness.json')
    assert witness['passed'] and witness['immutable_seed'] and witness['private_mutation_isolated']
    assert len(witness['comparisons']) == 9 and witness['fresh_environment_unpoisoned']
    job = read(PRIOR / 'job.json')
    spec = read(PRIOR / 'run_spec.json')
    assert all(sha(p) == h for p, h in job['source_sha256'].items())
    old_prepared = Path(spec['prepared'])
    assert all(sha(old_prepared / p) == h for p, h in spec['prepared_sources_sha256'].items())
    seed_manifest = read(SEED / 'seed.json')
    assert all(sha(SEED / p) == row['sha256'] for p, row in seed_manifest['files'].items())
    RUNTIME.mkdir()
    prepared = RUNTIME / 'prepared'
    shutil.copytree(PRIOR / 'prepared_sources', prepared)
    shutil.copyfile(ROOT / 'benchmarks/official_adk/venv_seed.py', prepared / 'venv_seed.py')
    fork_path = prepared / 'fork_worker.py'
    original_fork = fork_path.read_text()
    before = '    install(runtime.DATA)\n'
    after = before + ('    from venv_seed import install as install_venv_seed\n'
        '    install_venv_seed("/native-pip-seed")\n'
        '    print(json.dumps(dict(type="native_pip_seed", path="/native-pip-seed",\n'
        '        manifest_sha256=__import__("hashlib").sha256(Path("/native-pip-seed/seed.json").read_bytes()).hexdigest())), flush=True)\n')
    assert original_fork.count(before) == 1
    fork_path.write_text(original_fork.replace(before, after))
    assert fork_path.read_text().replace(after, before) == original_fork
    docker_path = prepared / 'benchmark.py'
    original_docker = docker_path.read_text()
    before_mount = "            *state, '--entrypoint', 'python3', IMAGE, '/reproduction/runtime.py', 'serve']"
    after_mount = "            '-v', f\"{c['native_pip_seed']}:/native-pip-seed:ro\",\n" + before_mount
    assert original_docker.count(before_mount) == 1
    docker_path.write_text(original_docker.replace(before_mount, after_mount))
    assert docker_path.read_text().replace(after_mount, before_mount) == original_docker
    state = RUNTIME / 'compaction_state'
    state.mkdir()
    initial = PRIOR / 'compaction_state_initial.json'
    shutil.copyfile(initial, state / 'state.json')
    old_config = read(PRIOR / 'prepared_sources/run-config.json')
    config = copy.deepcopy(old_config)
    assert config['cpu_threads'] == 24 and config['workspace_setup_slots'] == 8
    config.update(cpu_threads=26, workspace_setup_slots=16, native_pip_seed=str(SEED),
        compaction_state_dir=str(state), port=21395)
    reverse = copy.deepcopy(config)
    reverse.pop('native_pip_seed')
    reverse.update({k: old_config[k] for k in ('cpu_threads', 'workspace_setup_slots', 'compaction_state_dir', 'port')})
    assert reverse == old_config
    (prepared / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    for p in prepared.rglob('*.py'):
        ast.parse(p.read_text())
    for name in ('fork_worker.py', 'benchmark.py', 'venv_seed.py', 'run-config.json'):
        spec['prepared_sources_sha256'][name] = sha(prepared / name)
    spec.update(prepared=str(prepared), records=str(BASE / 'runs_mtp4_M32_seeded_setup16_CPU26_v395'),
        native_pip_seed_manifest_sha256=sha(SEED / 'seed.json'), native_pip_seed_witness_sha256=sha(witness_root / 'witness.json'))
    policy = ('One unqueued host-setup serving candidate after the actual-image native/seeded/native CPU '
        'witness: unchanged per-env native pip source/bytecode/CLI/packages, private inodes and read-only seed. '
        'Keep the exact V353 target, native MTP4 verification, BF16 state, q5 guard, M32/local2D, DP6/API6, '
        'B128/P8192/.95KV, 32K ceiling, actor inputs/tools/sampling/stops/caps and byte-exact14K initial '
        'adaptive state. Change only private pip bootstrap, setup8 to16, native CPU quota24 to26 matching '
        'queue affinity, and fresh namespaces. Preserve original64GiB startup/16GiB runtime disk guards. '
        '480s warmup/120s measured, 26CPU,200GiB Docker/208GiB queue, exclusiveGPUs0–5/1800s outer. '
        'No GPU admission until CPU fork integration passes and disk headroom is available. No causal '
        'speedup attribution, quality promotion or600s/all-ten-minute MFU qualification from this screen.')
    spec['user_policy'] = policy
    write(HERE / 'run_spec_v395.json', spec)
    shutil.copytree(prepared, HERE / 'prepared_sources_v395')
    write(HERE / 'seed_manifest_v395.json', seed_manifest)
    node = next(n for n in ast.parse(docker_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'docker_command')
    namespace = dict(Path=Path, IMAGE=spec['image'])
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(docker_path), 'exec'), namespace)
    command = namespace['docker_command'](config | dict(submission_dir=str(prepared / 'mini-swe-submission')),
        prepared, RUNTIME / 'CPU_argv_only', 'unused-seeded-v395')
    assert command[command.index('--cpus') + 1] == '26'
    assert command[command.index('--memory') + 1] == '200g'
    assert command.count(str(SEED) + ':/native-pip-seed:ro') == 1
    assert command[command.index('--gpus') + 1] == '"device=0,1,2,3,4,5"'
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 21395))
    write(HERE / 'pre_admission_v395.json', dict(passed=True, Docker_argv=command,
        exact_inverse_proofs=['fork bootstrap insertion', 'read-only seed mount insertion', 'four host/namespace config fields'],
        native_model_policy_unchanged=True, initial_state_sha256=sha(initial), policy=policy,
        enqueued=False, reason='CPU fork integration and original disk admission remain pending.'))
    job.update(label='adk-e2b-qat-MTP4-M32-seeded-setup16-CPU26-20261019-v395',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec', str(HERE / 'run_spec_v395.json'), '--output', '{output}'], decision=policy)
    paths = [Path(__file__), ROOT / 'benchmarks/official_adk/venv_seed.py',
        *[p for p in (HERE / 'prepared_sources_v395').rglob('*') if p.is_file()],
        HERE / 'run_spec_v395.json', HERE / 'seed_manifest_v395.json', HERE / 'pre_admission_v395.json']
    job['source_sha256'].update({str(p): sha(p) for p in paths})
    write(HERE / 'job_v395.json', job)
    print(json.dumps(dict(prepared=True, enqueued=False, pins=len(job['source_sha256']), seed_files=len(seed_manifest['files']))))

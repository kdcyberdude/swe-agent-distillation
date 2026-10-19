"""Regenerate missing pip seed bytes and rerun the unchanged native CPU gates."""
import argparse
import json
import marshal
import os
from pathlib import Path
import runpy
import subprocess

from inference_adk_setup_profile import IMAGE, sha, write
from inference_adk_venv_seed_witness import run as witness
from inference_adk_seeded_preload_witness import run as preload


def run(spec_path, output):
    spec = json.loads(spec_path.read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(sha(Path(p)) == h for p, h in spec['source_sha256'].items())
    assert IMAGE == spec['image_id']
    actual = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', IMAGE], text=True).strip()
    assert actual == spec['image_id']
    prepared = Path(spec['prepared'])
    assert all(sha(prepared / p) == h for p, h in spec['prepared_sources_sha256'].items())
    root = Path(spec['work'])
    assert root.is_relative_to('/alex/gemma_swe_artifacts')
    root.mkdir()
    original = root / 'original'
    original.mkdir()
    (original / 'tmp').mkdir()
    output.mkdir(parents=True)
    source = '''import json
from pathlib import Path
from swegemma.sandbox.subprocess import SubprocessManager
m = SubprocessManager(base_dir=Path('/work/sandboxes'), timeout_seconds=30)
m.base_dir.mkdir()
s = m.start()
p = str(m.sandboxes[s]['venv'])
Path('/work/native_original.json').write_text(json.dumps(dict(prefix=p, relative=str(Path(p).relative_to('/work'))))+'\\n')
'''
    name = f'e2b-native-pip-restore-v429-{os.getpid()}'
    command = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=2', '--memory=4g', '--memory-swap=4g', '--pids-limit=96',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
        '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'TMPDIR=/work/tmp',
        '--mount', f'type=bind,src={original},dst=/work', '--entrypoint=/opt/adk/bin/python',
        IMAGE, '-B', '-c', source]
    write(output / 'native_launch.json', dict(command=command))
    try:
        with (output / 'native.log').open('x') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=60)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    native = json.loads((original / 'native_original.json').read_text())
    # The Docker command writes a literal newline; accept no alternate path root.
    assert Path(native['prefix']).is_relative_to('/work/sandboxes')
    plan = dict(work=str(root / 'witness'), original_venv=str(original / native['relative']),
        original_prefix=native['prefix'], source_sha256=spec['source_sha256'])
    write(output / 'witness_plan.json', plan)
    witness(output / 'witness_plan.json', output / 'witness')
    seed = root / 'witness/seed'
    manifest_sha = sha(seed / 'seed.json')
    work = root / 'witness'
    environments = sorted((work / 'sandboxes').glob('*/venv'))
    assert len(environments) == 10
    signature = runpy.run_path(spec['signature_audit'])['signature']
    gold = environments[0]
    pycs = [p.relative_to(gold) for p in gold.rglob('*.pyc')]
    compared = 0
    for relative in pycs:
        expected = signature(marshal.loads((gold / relative).read_bytes()[16:]),
            '/work/' + str(gold.relative_to(work)))
        for env in environments:
            observed = signature(marshal.loads((env / relative).read_bytes()[16:]),
                '/work/' + str(env.relative_to(work)))
            assert observed == expected, (str(env), str(relative))
            compared += 1
    fork_plan = dict(work=str(root / 'preload'), prepared=str(prepared), seed=str(seed),
        seed_manifest_sha256=manifest_sha, source_sha256=spec['source_sha256'])
    write(output / 'preload_plan.json', fork_plan)
    preload(output / 'preload_plan.json', output / 'preload')
    result = dict(passed=True, seed=str(seed), seed_manifest_sha256=manifest_sha,
        seed_files=len(json.loads((seed / 'seed.json').read_text())['files']),
        compared_environments=len(environments), full_bytecode_comparisons=compared,
        explicit_nested_filename_line_exception_table_signature=True,
        witness=json.loads((work / 'witness.json').read_text()),
        preload=json.loads((root / 'preload/preload_witness.json').read_text()),
        scope='Recreated a missing generated pip seed from the same immutable actual image. '
              'Unchanged native/seeded/native package/CLI/private-file gates, full bytecode signatures '
              'and two real preload forks. Fresh manifest fingerprint is intentional; no GPU, model '
              'arithmetic, actor/grader, quality or MFU qualification.')
    write(output / 'completion.json', result)
    print(json.dumps({k: result[k] for k in ('passed', 'seed', 'seed_manifest_sha256',
        'seed_files', 'compared_environments', 'full_bytecode_comparisons')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.spec, args.output)

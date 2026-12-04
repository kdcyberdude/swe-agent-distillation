"""Rebuild the deleted pip cache using the original native equivalence witness."""
import argparse
import hashlib
import json
import marshal
import os
from pathlib import Path
import runpy
import subprocess
import sys

from inference_adk_setup_profile import IMAGE, sha, write
from inference_adk_venv_seed_witness import run


def rebuild(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(path) == digest for path,digest in spec['source_sha256'].items())
    root = Path(__file__).resolve().parents[2]
    source, work = Path(spec['source_work']), Path(spec['witness_work'])
    assert all(p.is_relative_to('/alex/gemma_swe_artifacts') for p in (source,work))
    source.mkdir(); (source/'tmp').mkdir(); output.mkdir(parents=True)
    name = 'e2b-native-pip-source-v474-' + str(os.getpid())
    body = ('import json;from pathlib import Path;from swegemma.sandbox.subprocess import SubprocessManager;'
        'manager=SubprocessManager(base_dir=Path("/work/sandboxes"),timeout_seconds=30);'
        'manager.base_dir.mkdir();sid=manager.start();p=manager.sandboxes[sid]["venv"];'
        'Path("/work/native_source.json").write_text(json.dumps(dict(relative=str(p.relative_to("/work")),prefix=str(p))))')
    command = ['docker','run','--rm','--pull=never','--name',name,'--runtime=runc','--network=none',
        '--read-only','--cap-drop=ALL','--user',f'{os.getuid()}:{os.getgid()}',
        '--cpus=2','--memory=4g','--memory-swap=4g','--pids-limit=96',
        '--cpuset-cpus='+','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/work/tmp',
        '--mount',f'type=bind,src={source},dst=/work',
        '--entrypoint=/opt/adk/bin/python',IMAGE,'-B','-c',body]
    write(output/'native_source_launch.json',dict(command=command))
    try:
        with (output/'native_source.log').open('x') as log:
            result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=60)
    finally:
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
    result.check_returncode()
    metadata = json.loads((source/'native_source.json').read_text())
    seed_plan = dict(work=str(work),original_venv=str(source/metadata['relative']),
        original_prefix=metadata['prefix'],source_sha256=spec['source_sha256'])
    write(output/'witness_plan.json',seed_plan)
    run(output/'witness_plan.json',output/'witness')
    witness = json.loads((work/'witness.json').read_text())
    assert witness['passed'] and len(witness['comparisons']) == 9
    assert witness['immutable_seed'] and witness['private_mutation_isolated'] and witness['fresh_environment_unpoisoned']
    old = json.loads(Path(spec['old_seed_manifest']).read_text())
    new = json.loads((work/'seed/seed.json').read_text())
    assert old['record'] == new['record'] and old['files'].keys() == new['files'].keys()
    sources = entries = 0
    for relative,expected in old['files'].items():
        assert new['files'][relative]['mode'] == expected['mode']
        if relative.endswith('.pyc') or relative == old['record']:
            continue
        data = (work/'seed'/relative).read_bytes()
        if relative.startswith('bin/'):
            data = data.replace(new['source_prefix'].encode(),old['source_prefix'].encode()); entries += 1
        assert hashlib.sha256(data).hexdigest() == expected['sha256'], relative
        sources += 1
    signature = runpy.run_path(spec['original_bytecode_audit'])['signature']
    environments = sorted((work/'sandboxes').glob('*/venv'))
    marker = Path('lib/python3.12/site-packages/pip/_internal/__init__.py')
    gold = next(p for p in environments if (p/marker).stat().st_mtime_ns != (work/'seed'/marker).stat().st_mtime_ns)
    pycs = [p.relative_to(gold) for p in gold.rglob('*.pyc')]
    compared = 0
    assert len(environments) == 10 and pycs
    for relative in pycs:
        expected = signature(marshal.loads((gold/relative).read_bytes()[16:]),'/work/'+str(gold.relative_to(work)))
        for environment in environments:
            actual = signature(marshal.loads((environment/relative).read_bytes()[16:]),'/work/'+str(environment.relative_to(work)))
            assert actual == expected, (str(environment),str(relative)); compared += 1
    assert 'torch' not in sys.modules
    report = dict(passed=True,seed=str(work/'seed'),seed_manifest_sha256=sha(work/'seed/seed.json'),
        witness_sha256=sha(work/'witness.json'),original_distribution_source_files_verified=sources,
        rebased_entrypoints_verified=entries,full_bytecode_comparisons=compared,
        explicit_nested_filename_line_exception_signature=True,witness=witness,
        scope='Cache restoration after authorized cleanup. Same pinned image, original native manager, '
              'same pip distribution source/modes and normalized entrypoints; original nine-environment '
              'native/seeded/native/private-mutation/CLI checks and full nested-bytecode proof pass. '
              'New seed manifest reflects new prefixes/pyc timestamps; no old hash is claimed. '
              'No GPU, actor, grader, model/arithmetic change or serving/MFU/quality qualification.')
    write(output/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('witness','scope')}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); rebuild(args.plan,args.output)

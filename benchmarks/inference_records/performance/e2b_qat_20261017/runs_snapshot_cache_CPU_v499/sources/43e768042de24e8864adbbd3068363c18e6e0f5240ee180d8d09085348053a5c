"""Admit input-only snapshot copies for every selected native task, as serving UID0."""
import argparse
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

import inference_adk_snapshot_copy_probe as probe
import inference_adk_snapshot_cache as cache
from inference_adk_setup_profile import IMAGE, sha, write


def selected():
    rows = json.loads(Path('/selection.json').read_text())['selected']
    ids = json.loads(Path('/task_ids.json').read_text())
    assert len({r['instance_id'] for r in rows}) == len(rows) == 129
    assert all(ids[r['number']-1] == r['instance_id'] for r in rows)
    return [r['instance_id'] for r in rows]


def build(spec, output):
    probe.INSTANCES = tuple(selected())
    probe.build(spec, output)
    entries = {}
    for instance in probe.INSTANCES:
        path = Path('/snapshot-cache') / f'{instance}.json'
        metadata = json.loads(path.read_text())
        entries[instance] = dict(metadata_sha256=sha(path), archive_sha256=metadata['archive_sha256'])
    write(Path('/snapshot-cache/manifest.json'), dict(format=1, entries=entries,
        native_setup_sha256=spec['native_setup_sha256'], tasks_sha256=sha(probe.DATA/'tasks.jsonl'),
        selection_sha256=sha('/selection.json'), image=IMAGE,
        scope='Native canonical input extraction only; no actor results, generated or reference patches, verifier data or checkpoints.'))


def compare(spec, output):
    setup, cls = probe.native()
    from swegemma.harness import agent_runner
    assert os.getuid() == os.getgid() == 0
    header = cache.install(Path('/snapshot-cache'), probe.DATA, Path('/selection.json'))
    instances = selected()
    tasks = {r['instance_id']:r for line in (probe.DATA/'tasks.jsonl').open()
        if (r := json.loads(line))['instance_id'] in instances}
    config = type('Config', (), dict(wheels_dir=probe.DATA/'wheels'))()
    rows, live_inodes = [], set()
    for instance in instances:
        source = Path('/snapshot-cache')/instance
        metadata = json.loads((source.parent/f'{instance}.json').read_text())
        reference = metadata['inventory']; archive_files = metadata['archive_files']
        controls, baseline, mutation = None, [], None
        for role in ('native','cached'):
            manager = probe.manager_for(cls, output/f'{instance}-{role}')
            sid = manager.start(); setup.setup_container_wheels(manager,sid,config)
            workspace = Path(manager.sandboxes[sid]['workspace'])
            begin = time.monotonic()
            function = setup.extract_snapshot if role=='native' else agent_runner.extract_snapshot
            function(manager,sid,probe.DATA/'snapshots'/f'{instance}.tgz')
            elapsed = time.monotonic()-begin
            state = probe.inventory(workspace)
            probe.equivalent(reference,state,archive_files)
            current = set(map(tuple,state['identities'].values()))
            if current & live_inodes:
                raise ValueError('Snapshot inode shared with another live environment')
            if role=='cached' and current & controls:
                raise ValueError('Snapshot inode shared with native control')
            write(output/f'{instance}-{role}.json',state)
            setup.setup_git_exclude(manager,sid)
            setup.install_editable_package(manager,sid)
            setup.install_test_dependencies(manager,sid,tasks[instance]['repo'],config=config)
            setup.setup_workspace_test_config(manager,sid,repo=tasks[instance]['repo'])
            setup.setup_baseline_commit(manager,sid,'baseline')
            result = manager.exec(sid,'git status --porcelain && git rev-parse _swegemma_baseline^{tree}')
            assert result.exit_code==0 and len(result.stdout.strip())==40
            baseline.append(result.stdout.strip())
            if role=='native':
                native_workspace = workspace
            else:
                name = next(n for n,r in reference['entries'].items() if r['kind']=='file'
                    and not n.startswith('.git/') and n not in ('pytest.ini','conftest.py') and r['mode'] & stat.S_IWUSR)
                original = sha(source/name)
                assert sha(native_workspace/name)==original
                (workspace/name).write_bytes(b'private mutation'); (workspace/name).chmod(0o600)
                assert sha(source/name)==sha(native_workspace/name)==original
                mutation = dict(path=name, cache_and_native_unchanged=True)
            identities = set()
            for parent, dirs, files in os.walk(workspace, followlinks=False):
                for name in files:
                    info = (Path(parent)/name).lstat()
                    if stat.S_ISREG(info.st_mode): identities.add((info.st_dev,info.st_ino))
            live_inodes.update(identities)
            if role=='native': controls = identities
            rows.append(dict(instance_id=instance,role=role,entries=len(state['entries']),
                extraction_seconds=elapsed,baseline_tree=result.stdout.strip(),uid=os.getuid(),gid=os.getgid()))
        assert baseline[0]==baseline[1]
        write(output/f'{instance}-admission.json',dict(passed=True,baseline_tree=baseline[0],mutation=mutation,
            distinct_cache_and_native_inodes=True,strict_initial_files=True))
    assert len(rows)==258
    cache.verify(Path('/snapshot-cache'),probe.DATA,Path('/selection.json'))
    write(output/'admission.json',dict(passed=True,canonical_inputs=129,private_environments=258,
        cache_header=header,rows=rows,uid=0,gid=0,cache_unchanged_after_all_mutations=True,
        scope='All selected native input environments match before baseline and native baseline trees '
              'match after setup. Every candidate uses the actual opt-in parent-installed function, '
              'private writable inodes and isolated mutation. CPU admission, not model quality or MFU.'))


def run(spec, output):
    def interrupt(signum, frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    assert all(sha(p)==h for p,h in spec['source_sha256'].items())
    assert all(sha(Path(spec['prepared'])/name)==h for name,h in spec['prepared_sources_sha256'].items())
    output.mkdir(parents=True,exist_ok=False)
    with (output/'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable,'-m','unittest','benchmarks.training_perf.test_inference_adk_snapshot_copy_probe',
            'benchmarks.training_perf.test_inference_adk_snapshot_cache'],stdout=log,stderr=subprocess.STDOUT,check=True)
    work=Path(spec['work']);assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail*os.statvfs(work.parent).f_frsize>=160*2**30
    work.mkdir();source=work/'cache';source.mkdir(mode=0o777);source.chmod(0o777)
    root=Path(__file__).resolve().parents[2]
    receipts=[];job_start=time.monotonic()
    for mode in ('build','compare'):
        directory=work/mode;directory.mkdir(mode=0o777);directory.chmod(0o777)
        temporary=directory/'tmp';temporary.mkdir(mode=0o777);temporary.chmod(0o777)
        name=f'e2b-all-snapshot-{mode}-{os.getpid()}'
        argv=['docker','run','--rm','--name',name,'--pull=never','--runtime=runc','--network=none',
            '--read-only','--cap-drop=ALL','--user=0:0','--cpus=4','--memory=16g','--memory-swap=16g','--pids-limit=128',
            '--cpuset-cpus='+','.join(map(str,sorted(os.sched_getaffinity(0)))),
            '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',
            '-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/kaggle/working/tmp',
            '--mount',f'type=bind,src={root/"data"},dst={probe.DATA},readonly',
            '--mount',f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
            '--mount',f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
            '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
            '--mount',f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
            '--mount',f'type=bind,src={spec["selection"]},dst=/selection.json,readonly',
            '--mount',f'type=bind,src={root/"benchmarks/task_ids.json"},dst=/task_ids.json,readonly',
            '--mount',f'type=bind,src={directory},dst=/kaggle/working',
            '--mount',f'type=bind,src={source},dst=/snapshot-cache'+(',readonly' if mode=='compare' else ''),
            '--entrypoint=/opt/adk/bin/python',IMAGE,'-B','/code/inference_adk_snapshot_cache_build.py',
            '--inside',mode,'--plan','/plan.json','--output','/kaggle/working']
        write(output/f'{mode}_launch.json',dict(command=argv))
        begin=time.monotonic()
        try:
            with (output/f'{mode}.log').open('x') as log:
                result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=min(650,1130-(time.monotonic()-job_start)))
        finally: subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
        receipts.append(dict(mode=mode,exit_code=result.returncode,seconds=time.monotonic()-begin))
        write(output/f'{mode}_receipt.json',receipts[-1]);result.check_returncode()
    write(output/'completion.json',dict(passed=True,work=str(work),receipts=receipts,
        manifest_sha256=sha(source/'manifest.json'),admission_sha256=sha(work/'compare/admission.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside',choices=('build','compare'))
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();spec=json.loads(args.plan.read_text())
    {'build':build,'compare':compare}[args.inside](spec,args.output) if args.inside else run(spec,args.output)

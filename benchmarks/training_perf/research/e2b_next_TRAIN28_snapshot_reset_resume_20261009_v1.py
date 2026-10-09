"""Bounded fresh published Rich snapshot/tree proof; no task outcomes or Docker."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import tarfile
import tempfile
import time
import traceback
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRESPEC = HERE/'e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json'
PRESPEC_SHA = 'cbcec6e48bab23727adcb06a9a4f53867e30ccdf3762f4ab2348c608f4d86b9b'
UPSTREAM = HERE/'e2b-next-TRAIN28-upstream-commit-resume-20261009-v1.json'
RESET = HERE/'e2b-next-TRAIN28-snapshot-reset-evidence-resume-20261009-v1.json'


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): digest.update(block)
    return digest.hexdigest()


def ref(path): return {'path': str(Path(path).absolute()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Allocated CPU45/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20)); signal.alarm(180)
    began = time.monotonic(); spec = json.loads(PRESPEC.read_text())
    require(sha(PRESPEC) == PRESPEC_SHA, 'Independent prespec changed')
    line = Path(spec['dataset_row']['path']).read_bytes().splitlines()[spec['dataset_row']['line_number']-1]
    require(hashlib.sha256(line).hexdigest() == spec['dataset_row']['raw_line_sha256'], 'Original row without newline changed')
    task = json.loads(line)
    require(task['instance_id'] == 'fastapi_13537' and task['repo'] == 'fastapi/fastapi' and task['base_commit'] == '3b4b5ab8c819dce27fbaf0aa0a9c74b7f3255ec0', 'Selected task metadata changed')
    url = 'https://api.github.com/repos/fastapi/fastapi/git/commits/'+task['base_commit']
    with urllib.request.urlopen(urllib.request.Request(url, headers={'Accept':'application/vnd.github+json','User-Agent':'gemma-swe-bounded-snapshot-proof'}), timeout=20) as response:
        raw = response.read(2**20+1); status = response.status
    require(status == 200 and len(raw) <= 2**20, 'Primary commit response exceeded bounds')
    upstream = json.loads(raw); require(upstream['sha'] == task['base_commit'], 'Primary commit identity differs')
    with UPSTREAM.open('xb') as stream: stream.write(raw)
    write(HERE/'e2b-next-TRAIN28-upstream-fetch-receipt-resume-20261009-v1.json',
          {'url':url,'HTTP_status':status,'response_bytes':len(raw),'retained_response':ref(UPSTREAM),'requests':1,'no_task_outcomes_read':True})
    snapshot = ROOT/'data/snapshots/fastapi_13537.tgz'
    with tarfile.open(snapshot) as archive:
        members = archive.getmembers(); expanded = sum(m.size for m in members)
        require(expanded <= 4*2**30 and all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members), 'Archive disk/path contract exceeded')
    snapshot_ref = ref(snapshot)
    original = ROOT/'benchmarks/run_one.py'
    module_spec = importlib.util.spec_from_file_location('_TRAIN28_original_runner_reset_only', original)
    runner = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(runner)
    with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN28-reset-') as temporary:
        tmp = Path(temporary)
        workspace = runner.start_workspace({'instance_id':task['instance_id']}, tmp/'original-reset')
        head = runner.command(['git','rev-parse','HEAD'], cwd=workspace, timeout=10)
        tree = runner.command(['git','rev-parse','HEAD^{tree}'], cwd=workspace, timeout=10)
        clean = runner.command(['git','status','--porcelain=v1','--untracked-files=all','--ignored'], cwd=workspace, timeout=10)
        require(head.returncode == tree.returncode == clean.returncode == 0 and tree.stdout.strip() == upstream['tree']['sha'] and not clean.stdout,
                'Published snapshot is not a fresh clean exact upstream tree')
        disk = sum(p.stat().st_size for p in tmp.rglob('*') if p.is_file())
        require(disk <= 4*2**30, 'Actual temporary disk exceeded1GiB')
    peak = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    require(peak <= 512*2**20, 'Actual snapshot proof RSS exceeded allocation')
    write(RESET, {'schema':'e2b_next_TRAIN28_snapshot_reset_CPU_evidence_v1','status':'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS',
        'task_number':28,'task_id':task['instance_id'],'dataset_row':spec['dataset_row'],'snapshot':snapshot_ref,
        'primary_upstream':ref(UPSTREAM),'primary_url':url,'original_runner':ref(original),'source':ref(__file__),
        'reset':{'schema':'published_fast_import_snapshot_reset_v2','base_commit':task['base_commit'],'snapshot_head':head.stdout.strip(),
            'snapshot_tree':tree.stdout.strip(),'upstream_tree':upstream['tree']['sha'],'fresh_index_worktree_clean':True,'upstream_commit_source':ref(UPSTREAM)},
        'native_commands':[{'argv':v.args,'exit_code':v.returncode,'stdout':v.stdout,'stderr':v.stderr} for v in (head,tree,clean)],
        'expanded_archive_bytes':expanded,'actual_temp_disk_bytes':disk,'temporary_folders':1,'temporary_removed_after_exit':True,
        'CPU':{'affinity':[45],'wall_seconds':time.monotonic()-began,'actual_VmHWM_bytes':peak,'RLIMIT_AS_bytes':512*2**20,
            'actual_RSS_limit_bytes':512*2**20,'external_seconds':210,'worker_seconds':180},'GPU_Docker_framework_calls':0,'new_task_outcomes_read':False})
    signal.alarm(0); print(json.dumps({'status':'PASS','reset':ref(RESET),'upstream':ref(UPSTREAM),'actual_VmHWM_bytes':peak}))


if __name__ == '__main__':
    try: main()
    except BaseException:
        failure = HERE/'e2b-next-TRAIN28-snapshot-reset-failure-resume-20261009-v1.json'
        write(failure, {'status':'FAIL','source':ref(__file__),'traceback':traceback.format_exc(),'GPU_Docker_framework_calls':0})
        raise

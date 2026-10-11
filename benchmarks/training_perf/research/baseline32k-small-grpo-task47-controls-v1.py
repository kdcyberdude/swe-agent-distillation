"""Default-off original task47 reset/reference/empty controls after SFT closure."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'baseline32k-small-grpo-task47-continuation-readiness-PREP-v1.json'
IMAGE='sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a'
BOUNDS=dict(controller_seconds=240,worker_seconds=230,command_seconds=45,
    controller_RSS_bytes=4*2**30,Docker_memory_bytes=8*2**30,output_bytes=512*2**20,
    retained_disk_headroom_bytes=8*2**30,parent_virtual_address_bytes=32*2**30,
    CPU=44,Docker_CPU=[44],Docker_cpus=1,upstream_request_seconds=20,
    upstream_response_bytes=2**20,image_pull=False,GPU_calls=0)


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def stat(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def read(path):
    path=Path(path);require(path.stat().st_size<=2**20,'Compact metadata only')
    return json.loads(path.read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def gate(args):
    require(os.environ.get('BASELINE32K_TASK47_ROOT_PREP_ADMITTED')=='1'
        and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={44},
        'Root-coordinated single CPU44 functional controls; no GPU')
    receipt=Path(args.after_receipt).resolve()
    expected=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-SFT600-original-query600-v1/receipt.json'
    require(receipt==expected and sha(receipt)==args.after_receipt_sha256 and read(receipt)['finished_utc'],
        'Actual closed controlled SFT receipt before functional source/grade work')
    plan=read(PREP)
    require(plan['default_off'] and not plan['dispatch_allowed'] and plan['canonical_selection']['task_number']==47,
        'Held canonical task47 functional readiness only')
    for path,digest in plan['canonical_selection']['source_sha256'].items():
        require(sha(path)==digest,'Unchanged original source or input metadata')
    require(sha(__file__)==plan['controls_source']['sha256'],'Frozen owned control source')
    snapshot=plan['canonical_selection']['snapshot']
    require(stat(snapshot['path'])==snapshot['stat_only'],'Unchanged immutable snapshot stat before read')
    require(shutil.disk_usage(ROOT).free>=BOUNDS['retained_disk_headroom_bytes']+BOUNDS['output_bytes'],
        'Eight GiB retained headroom plus bounded owned output')
    return plan,dict(path=str(receipt),sha256=args.after_receipt_sha256,exit_code=read(receipt)['exit_code'])


def work(args):
    plan,closed=gate(args);started=time.monotonic();output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False);deadline=started+BOUNDS['worker_seconds']
    path=ROOT/'benchmarks/run_one.py'
    spec=importlib.util.spec_from_file_location('_unchanged_original_task47_verifier',path)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    task=runner.load_task('requests_7328');selected=plan['canonical_selection']['dataset_row']
    require(all(task[key]==selected[key] for key in ('instance_id','repo','base_commit','created_at')),
        'Exact original task47 source row')
    raw=next(line for index,line in enumerate((ROOT/'data/tasks.jsonl').open('rb'),1) if index==selected['line_number'])
    require(hashlib.sha256(raw).hexdigest()==selected['raw_line_sha256'] and json.loads(raw)==task,
        'Exact selected original task row, never forwarded to actor')
    original_command=runner.command
    def bounded(command,*,cwd=None,timeout=None):
        require(time.monotonic()<deadline,'Bounded functional control deadline')
        result=original_command(command,cwd=cwd,timeout=min(timeout or 45,45,max(1,deadline-time.monotonic())))
        size=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        require(size<=BOUNDS['output_bytes'],'Bounded owned output including current workspaces')
        require(shutil.disk_usage(ROOT).free>=BOUNDS['retained_disk_headroom_bytes'],'Retained disk headroom')
        return result
    runner.command=bounded
    report=dict(task_number=47,instance_id=task['instance_id'],bounds=BOUNDS,
        original_runner_sha256=sha(path),source_sha256=sha(__file__),PREP_sha256=sha(PREP),
        closed_SFT_receipt=closed,GPU_calls=0,actor_rollouts=0,numerical_qualified=False,
        training_quality_qualified=False,wholejob_performance_comparable=False,passed=False)
    def interrupted(signum,frame):raise InterruptedError('Functional control terminated '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        snapshot=Path(plan['canonical_selection']['snapshot']['path']);snapshot_sha=sha(snapshot)
        require(stat(snapshot)==plan['canonical_selection']['snapshot']['stat_only'],'Snapshot unchanged during source hash')
        with tempfile.TemporaryDirectory(prefix='task47-reset-',dir=output) as temporary:
            workspace=runner.start_workspace({'instance_id':task['instance_id']},Path(temporary)/'reset')
            head=bounded(['git','rev-parse','HEAD'],cwd=workspace)
            tree=bounded(['git','rev-parse','HEAD^{tree}'],cwd=workspace)
            clean=bounded(['git','status','--porcelain=v1','--untracked-files=all','--ignored'],cwd=workspace)
            require(head.returncode==tree.returncode==clean.returncode==0 and not clean.stdout,'Original clean snapshot reset')
            original=bounded(['git','cat-file','-e',task['base_commit']+'^{commit}'],cwd=workspace)
            if original.returncode==0:
                published=bounded(['git','rev-parse',task['base_commit']+'^{tree}'],cwd=workspace)
                require(published.returncode==0,'Archived original commit tree')
                upstream_tree=published.stdout.strip();basis='Archived exact original Git commit object'
                original_object=bounded(['git','cat-file','-p',task['base_commit']],cwd=workspace)
                require(original_object.returncode==0,'Actual archived commit object')
                (output/'upstream-commit-object.txt').write_text(original_object.stdout)
            else:
                url='https://api.github.com/repos/psf/requests/git/commits/'+task['base_commit']
                request=urllib.request.Request(url,headers={'Accept':'application/vnd.github+json','User-Agent':'gemma-swe-bounded-reset-proof'})
                with urllib.request.urlopen(request,timeout=BOUNDS['upstream_request_seconds']) as response:
                    body=response.read(BOUNDS['upstream_response_bytes']+1)
                    require(response.status==200 and len(body)<=BOUNDS['upstream_response_bytes'],'Bounded published commit metadata')
                commit=json.loads(body);require(commit['sha']==task['base_commit'],'Exact primary published commit')
                upstream_tree=commit['tree']['sha'];basis='Bounded exact GitHub commit metadata; no Git/model/image/package fetch'
                (output/'upstream-commit.json').write_bytes(body)
                report['primary_upstream_url']=url
            require(tree.stdout.strip()==upstream_tree,'Original clean snapshot tree equals exact published baseline')
            reset=dict(snapshot_sha256=snapshot_sha,base_commit=task['base_commit'],snapshot_head=head.stdout.strip(),
                snapshot_tree=tree.stdout.strip(),published_tree=upstream_tree,proof_basis=basis,clean=True)
        write(output/'reset.json',reset);report['reset']=reset
        os.environ['GRPO_LAB_BOUNDED_DOCKER']='1'
        original_args=runner.docker_args
        def docker_args(workspace,network='none'):
            args=original_args(workspace,network=network)
            require('--memory=8g' in args,'Original eight GiB container cap')
            return [('--cpus=1' if s=='--cpus=2' else s) for s in args]+['--cpuset-cpus=44','--pull=never']
        runner.docker_args=docker_args
        image=bounded(['docker','image','inspect',runner.IMAGE,'--format','{{.Id}}'])
        require(image.returncode==0 and image.stdout.strip()==IMAGE,'Actual original cached grader image; no pull')
        results={}
        for name,patch in (('reference',task['patch']),('empty','')):
            directory=output/name;directory.mkdir()
            results[name]=runner.verify(task,patch,directory)
            write(output/(name+'.json'),results[name])
        require(results['reference']['resolved'] and results['reference']['pytest_exit_code']==0
            and results['empty']['resolved'] is False and results['empty']['failure_stage']=='pytest'
            and results['empty']['pytest_exit_code']==1 and all(v['excluded_tests']==[] for v in results.values()),
            'Actual original reference pass and empty fail without exclusions')
        report.update(passed=True,actual_image_id=image.stdout.strip(),results=results,
            actual_test_targets=results['reference']['test_targets'],network='Original requests bridge unchanged',
            resource_cohort='One CPU44/one Docker CPU instead of prior43-44/twoCPUs; functional readiness only')
    except BaseException as error:
        report['error']=type(error).__name__+': '+str(error);raise
    finally:
        # Original verify owns normal cleanup; this targets only our own name on failure.
        subprocess.run(['docker','rm','-f',f'verify-{os.getpid()}-requests_7328'],capture_output=True,timeout=10)
        report.update(seconds=time.monotonic()-started,peak_controller_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        write(output/'result.json',report)


def controls(args):
    gate(args);began=time.monotonic();output=Path(args.output).resolve();summary=output.parent/(output.name+'.controller.json')
    require(output.parent==ROOT/'benchmarks/results/training_perf' and output.name=='baseline32k-small-grpo-task47-controls-v1',
        'Exact new owned functional output prefix')
    require(not output.exists() and not summary.exists(),'New owned functional control outputs')
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--output',str(output),
        '--after-receipt',args.after_receipt,'--after-receipt-sha256',args.after_receipt_sha256]
    parent=os.getpid()
    def child():
        import ctypes
        require(ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent,'Owned child lifetime')
        resource.setrlimit(resource.RLIMIT_AS,(BOUNDS['parent_virtual_address_bytes'],BOUNDS['parent_virtual_address_bytes']))
        resource.setrlimit(resource.RLIMIT_FSIZE,(BOUNDS['output_bytes'],BOUNDS['output_bytes']))
    process=subprocess.Popen(command,start_new_session=True,preexec_fn=child);peak=0;record=dict(passed=False,command=command,worker_PID=process.pid,bounds=BOUNDS)
    def interrupted(signum,frame):raise InterruptedError('Functional controller terminated '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while process.poll() is None:
            require(time.monotonic()-began<BOUNDS['controller_seconds']-10,'Bounded controls with cleanup reserve')
            rss=0
            for pid in (os.getpid(),process.pid):
                status=Path('/proc')/str(pid)/'status'
                if status.exists():rss+=next((int(line.split()[1])*1024 for line in status.read_text().splitlines() if line.startswith('VmRSS:')),0)
            peak=max(peak,rss);require(rss<=BOUNDS['controller_RSS_bytes'],'Four GiB aggregate controller/worker RSS')
            time.sleep(.1)
        require(process.returncode==0 and read(output/'result.json')['passed'],'Actual unchanged control results required')
        record['passed']=True
    except BaseException as error:record['error']=type(error).__name__+': '+str(error);raise
    finally:
        if process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
        subprocess.run(['docker','rm','-f',f'verify-{process.pid}-requests_7328'],capture_output=True,timeout=5)
        record.update(worker_exit_code=process.returncode,seconds=time.monotonic()-began,peak_controller_worker_RSS_bytes=peak)
        write(summary,record)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--controls',action='store_true');mode.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--after-receipt');parser.add_argument('--after-receipt-sha256')
    args=parser.parse_args()
    if not args.controls and not args.worker:print('{"default_off":true,"GPU_Docker_framework_network_calls":0}')
    else:
        require(args.output is not None and args.after_receipt and args.after_receipt_sha256,'Actual owned outputs and closed SFT evidence')
        (controls if args.controls else work)(args)

"""Measure unchanged blocked host RPC clients without actors, Docker or GPUs."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PRIOR=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP=HERE/'fork_client_footprint_v648'
WORK=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/fork_client_footprint_v648')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(35)
    helper=PRIOR/'prepared_sources/fork_worker.py'
    digest=hashlib.sha256(helper.read_bytes()).hexdigest()
    assert digest==json.loads((PRIOR/'run_spec.json').read_text())['prepared_sources_sha256']['fork_worker.py']
    WORK.mkdir();PREP.mkdir();children=[];connections=[];rows=[]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with socket.socket(socket.AF_UNIX) as listener:
        fd=os.open(WORK,os.O_RDONLY|os.O_DIRECTORY)
        try:listener.bind(f'/proc/self/fd/{fd}/fork.sock')
        finally:os.close(fd)
        listener.listen(3);listener.settimeout(8)
        try:
            for index in range(3):
                command=[sys.executable,str(helper),'task','--directory',str(WORK),
                    '--instance','CPU_fixture','--episode-key',f'CPU_fixture_{index}',
                    '--deadline',str(time.monotonic()+20)]
                children.append(subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env))
            for _ in children:
                client,_=listener.accept();client.settimeout(5)
                with client.makefile('rb') as stream:message=json.loads(stream.readline(4096))
                assert message['instance_id']=='CPU_fixture';connections.append(client)
            for child in children:
                assert child.poll() is None
                counters={line.split(':',1)[0]:int(line.split()[1])*1024
                          for line in Path(f'/proc/{child.pid}/smaps_rollup').read_text().splitlines()[1:]
                          if len(line.split())==3 and line.split()[2]=='kB'}
                rows.append(dict(pid=child.pid,**{key:counters[key] for key in ('Rss','Pss','Private_Clean','Private_Dirty')}))
        finally:
            for client in connections:
                try:client.sendall(b'{"exit_code":0}\n')
                finally:client.close()
            for child in children:
                try:out,err=child.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate();out,err=child.communicate(timeout=5)
                (WORK/(str(child.pid)+'.stdout')).write_bytes(out)
                (WORK/(str(child.pid)+'.stderr')).write_bytes(err)
                assert child.returncode==0,(child.returncode,err)
    result=dict(passed=True,helper_sha256=digest,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.executable,clients=rows,fixture_clients=3,planned_actor_lanes=768,
        scaled_private_dirty_GiB_at_768=[row['Private_Dirty']*768/2**30 for row in rows],
        GPU_devices_requested=False,acting_model=False,Docker=False,
        scope='Actual unchanged host task-CLI interpreter blocked on a local fixture RPC. '
              'No evaluator/task/model/server is started. Per-client private-dirty pages are '
              'measured in three isolated processes; linear scaling is an admission estimate, '
              'not a measured768-client peak or complete outside-container footprint. Include '
              'controller/shared-library/thread/subprocess overhead separately before memory admission.')
    with (PREP/'readout.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

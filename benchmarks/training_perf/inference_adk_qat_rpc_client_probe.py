"""CPU-only parity, original-server deadline and idle-footprint gate for a native waiter."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
HELPER=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/prepared_sources/fork_worker.py'


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def original():
    spec=importlib.util.spec_from_file_location('original_fork',HELPER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def fixture_server(directory):
    def evaluate(instance,key):
        write(directory/'episodes'/key/'fixture_actor.json',dict(pid=os.getpid(),group=os.getpgrp(),instance=instance,key=key))
        if instance=='fixture_failure':raise RuntimeError('Declared CPU fixture failure')
        if instance=='fixture_wait':time.sleep(5)
        write(directory/'episodes'/key/'result.json',dict(status='completed',fixture=True))
    original().serve(directory,evaluate,4,60)


def argv(executable,directory,deadline,instance='fixture_task',key='fixture_key'):
    return executable+['task','--directory',str(directory),'--instance',instance,
                       '--episode-key',key,'--deadline',str(deadline)]


def listener(directory):
    directory.mkdir(parents=True)
    descriptor=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
    server=socket.socket(socket.AF_UNIX);server.bind(f'/proc/self/fd/{descriptor}/fork.sock');server.listen(8)
    return descriptor,server


def wire(executable,directory,reply,deadline):
    descriptor,server=listener(directory);seen=[];errors=[]
    def exchange():
        try:
            connection,_=server.accept()
            with connection:
                with connection.makefile('rb') as stream:seen.append(stream.readline(4096))
                for piece in reply:
                    connection.sendall(piece);time.sleep(.002)
        except BaseException as error:errors.append(repr(error))
    thread=threading.Thread(target=exchange);thread.start()
    try:
        result=subprocess.run(argv(executable,directory,deadline),capture_output=True,timeout=20)
        thread.join(timeout=2);assert not thread.is_alive() and not errors,errors
        return result,seen
    finally:
        server.close();os.close(descriptor)


def footprint(executable,directory):
    descriptor,server=listener(directory);clients=[];connections=[]
    try:
        for index in range(3):
            process=subprocess.Popen(argv(executable,directory,time.monotonic()+45,key=f'fixture_{index}'),
                stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            clients.append(process);server.settimeout(5);connection,_=server.accept();connections.append(connection)
            with connection.makefile('rb') as stream:json.loads(stream.readline(4096))
        rows=[]
        for process in clients:
            assert process.poll() is None
            values={key:int(value.split()[0])*1024 for line in Path(f'/proc/{process.pid}/smaps_rollup').read_text().splitlines()[1:]
                    if ':' in line for key,value in [line.split(':',1)]}
            rows.append(dict(pid=process.pid,**{key:values[key] for key in ('Rss','Pss','Private_Dirty','Private_Clean')}))
        for connection in connections:connection.sendall(b'{"exit_code":0}\n')
        for process in clients:
            out,err=process.communicate(timeout=3);assert process.returncode==0 and not out and not err
        return dict(rows=rows,scaled_private_GiB_at768=max(row['Private_Dirty']+row['Private_Clean'] for row in rows)*768/2**30,
                    scaled_PSS_GiB_at768=max(row['Pss'] for row in rows)*768/2**30)
    finally:
        for process in clients:
            if process.poll() is None:process.kill()
            process.wait()
        for connection in connections:connection.close()
        server.close();os.close(descriptor)


def reply_timeout(executable,directory):
    descriptor,server=listener(directory);process=None;connection=None
    started=time.monotonic()
    try:
        process=subprocess.Popen(argv(executable,directory,started-1),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        server.settimeout(5);connection,_=server.accept()
        with connection.makefile('rb') as stream:json.loads(stream.readline(4096))
        out,err=process.communicate(timeout=18)
        elapsed=time.monotonic()-started
        assert process.returncode==1 and not out and err and 15.5<=elapsed<18
        return elapsed
    finally:
        if process is not None:
            if process.poll() is None:process.kill()
            process.wait()
        if connection is not None:connection.close()
        server.close();os.close(descriptor)


def probe(output):
    output.mkdir(parents=True)
    work=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_rpc_client_v684');work.mkdir()
    source=Path(__file__).with_name('inference_adk_qat_rpc_client.c');binary=work/'rpc_client'
    command=['cc','-std=c11','-O2','-Wall','-Wextra','-Werror',str(source),'-o',str(binary)]
    result=subprocess.run(command,capture_output=True,text=True,timeout=20)
    write(output/'compile.json',dict(command=command,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,
        compiler_version=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],source_sha256=sha(source)))
    result.check_returncode();native=[str(binary)];python=[sys.executable,str(HELPER)]
    deadline=time.monotonic()+60;cases=[]
    for code in (0,1,124,137,-9):
        reply=json.dumps(dict(exit_code=code)).encode()+b'\n'
        original_result,first=wire(python,work/f'wire_python_{code}',[reply[:8],reply[8:]],deadline)
        native_result,second=wire(native,work/f'wire_native_{code}',[reply[:8],reply[8:]],deadline)
        assert original_result.returncode==native_result.returncode==(code&255)
        assert first==second and not native_result.stdout and not original_result.stdout
        cases.append(dict(kind='exact_request_fragmented_reply',code=code,request_bytes=first[0].decode(),exit_code=native_result.returncode))
    for index,reply in enumerate((b'',b'{}\n',b'{"exit_code":01}\n',b'{"exit_code":1.5}\n',b'x'*4096,b'{"exit_code":0}\0\n')):
        first,_=wire(python,work/f'invalid_python_{index}',[reply],deadline)
        second,_=wire(native,work/f'invalid_native_{index}',[reply],deadline)
        assert first.returncode==second.returncode==1
        cases.append(dict(kind='malformed_reply',index=index,exit_code=1))
    long_directory=work/('a'*80)/('b'*80)
    first,seen=wire(native,long_directory,[b'{"exit_code":0}\n'],time.monotonic()+30)
    assert len(str(long_directory))>108 and first.returncode==0 and len(seen)==1
    cases.append(dict(kind='original_proc_directory_FD_long_path',passed=True))
    for backend,executable in [('original',python),('native',native)]:
        elapsed=reply_timeout(executable,work/f'reply_timeout_{backend}')
        cases.append(dict(kind='original_total_reply_grace',backend=backend,observed_seconds=elapsed,exit_code=1))
    server_directory=work/'original_server';server_directory.mkdir();(server_directory/'episodes').mkdir()
    with (output/'original_server.log').open('x') as log:
        server=subprocess.Popen([sys.executable,'-B',str(Path(__file__)),'--serve-fixture','--output',str(server_directory)],
            stdout=log,stderr=subprocess.STDOUT)
        try:
            limit=time.monotonic()+5
            while not (server_directory/'fork_ready.json').exists():
                assert server.poll() is None and time.monotonic()<limit
                time.sleep(.01)
            for backend,executable in [('original',python),('native',native)]:
                for instance,delay,expected in [('fixture_task',2,0),('fixture_failure',2,1),('fixture_wait',.25,124),('fixture_task',-1,124)]:
                    key=f'{backend}_{instance}_{expected}';(server_directory/'episodes'/key).mkdir()
                    result=subprocess.run(argv(executable,server_directory,time.monotonic()+delay,instance,key),
                        capture_output=True,timeout=18)
                    assert result.returncode==expected,(backend,instance,result.stderr)
                    actor=server_directory/'episodes'/key/'fixture_actor.json'
                    if instance=='fixture_wait':assert actor.is_file(),'Require an actual running actor cancellation'
                    if actor.exists():
                        pid=json.loads(actor.read_text())['pid']
                        try:os.kill(pid,0)
                        except ProcessLookupError:pass
                        else:raise AssertionError('Original parent must reap the completed actor')
                    cases.append(dict(kind='unchanged_real_fork_parent',backend=backend,instance=instance,
                        deadline_delay_seconds=delay,exit_code=result.returncode,actor_reaped=True))
            assert original().request(server_directory,dict(stop=True),2)['exit_code']==0
            assert server.wait(timeout=3)==0
        finally:
            if server.poll() is None:server.terminate()
            server.wait(timeout=3)
    baseline=footprint(python,work/'footprint_python');candidate=footprint(native,work/'footprint_native')
    assert candidate['scaled_private_GiB_at768']<1 and baseline['scaled_private_GiB_at768']-candidate['scaled_private_GiB_at768']>1
    report=dict(passed=True,transport_cases=cases,original_source=str(HELPER),original_source_sha256=sha(HELPER),
        native_source_sha256=sha(source),binary=str(binary),binary_sha256=sha(binary),
        baseline_footprint=baseline,candidate_footprint=candidate,CPU_only=True,GPU_initialized=False,
        numerical_qualified=False,performance_qualified=False,quality_qualified=False,
        scope='Exact original task-wire bytes, fragmented replies/status mapping, long directory-FD paths, '
            'and actual unchanged CPU-only fork parent success/failure/deadline/reaping controls. '
            'Three blocked clients per implementation measure footprint, not a768-client peak. '
            'Original actor/task/model/tool/quality policies unchanged; no serving integration or GPU successor.')
    write(output/'completion.json',report);print(json.dumps({k:report[k] for k in ('passed','baseline_footprint','candidate_footprint')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--serve-fixture',action='store_true')
    args=parser.parse_args()
    fixture_server(args.output) if args.serve_fixture else probe(args.output)

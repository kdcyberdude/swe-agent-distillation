"""After explicit permission, pause only SwarmUI backend10 during one leased SFT proof."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time
import urllib.request

HERE=Path(__file__).resolve().parent


class BackendAPI:
    def __init__(self):
        self.session=None
        self.session=self.request('GetNewSession',{})['session_id']

    def request(self,route,arguments):
        arguments=dict(arguments)
        if self.session is not None:arguments['session_id']=self.session
        request=urllib.request.Request('http://127.0.0.1:7801/API/'+route,
            data=json.dumps(arguments).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=180) as response:value=json.load(response)
        if 'error' in value:raise RuntimeError('SwarmUI '+route+' failed: '+str(value['error']))
        return value

    def backend(self):
        value=self.request('ListBackends',{})
        values=value.get('list',value)
        if isinstance(values,dict):values=values.values()
        backend=next(v for v in values if v['id']==10)
        settings=backend['settings']
        return dict(id=backend['id'],type=backend['type'],enabled=backend['enabled'],
            status=backend['status'],GPU_ID=str(settings.get('gpu_id',settings.get('GPU_ID'))))

    def toggle(self,enabled):
        result=self.request('ToggleBackend',dict(backend_id=10,enabled=enabled))
        if result.get('result') not in ('Success.','No change.'):
            raise RuntimeError('Scoped backend toggle did not acknowledge completion')

    def wait_running(self):
        deadline=time.monotonic()+120
        while True:
            backend=self.backend()
            if backend['enabled'] and backend['status']=='running':return backend
            if time.monotonic()>=deadline:raise TimeoutError('Backend10 restoration did not reach running within120s')
            time.sleep(2)


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


@contextmanager
def pause_backend(api,output,*,approved):
    if not approved:raise PermissionError('Explicit user permission for temporary backend10 disable/restore required')
    before=api.backend()
    if (before['id']!=10 or before['type']!='comfyui_selfstart' or before['GPU_ID']!='6'
            or before['enabled'] is not True):
        raise ValueError('Only the originally enabled GPU6 ComfyUI backend10 is authorized')
    state=dict(before=before,phase='disabling',restored=False,shared_GPU_stack_untouched=True)
    path=output/'backend-isolation.json';write(path,state)
    try:
        api.toggle(False)
        disabled=api.backend()
        if disabled['enabled'] or disabled['status']!='disabled':
            raise ValueError('Backend10 must finish its cooperative shutdown before measurement')
        state.update(phase='disabled',disabled=disabled);write(path,state)
        yield state
    finally:
        state['phase']='restoring';write(path,state)
        api.toggle(True)
        restored=api.wait_running()
        state.update(phase='restored',restored=True,after=restored);write(path,state)


def run_stage(script,arguments,cores):
    previous=sys.argv
    handlers={number:signal.getsignal(number) for number in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
    try:
        os.sched_setaffinity(0,cores)
        sys.argv=[str(HERE/script),*map(str,arguments)]
        runpy.run_path(str(HERE/script),run_name='__main__')
    finally:
        signal.alarm(0)
        for number,handler in handlers.items():signal.signal(number,handler)
        os.sched_setaffinity(0,cores)
        sys.argv=previous


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True);p.add_argument('--approval',type=Path,required=True)
    a=p.parse_args();approval=json.loads(a.approval.read_text())
    approved=(approval.get('approved') is True and approval.get('backend_id')==10
        and approval.get('scope')=='temporary_disable_restore_during_SFT62_measurement')
    if not approved:raise PermissionError('Actual explicit user authorization required before any service action')
    import small_sft62_pair as pair
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=list(pair.UUIDS):
        raise ValueError('Exact queue-leased GPUs0–5 required before the scoped service action')
    pair.leases.inherited_leases(pair.leases.LAB,list(pair.UUIDS))
    cores=sorted(os.sched_getaffinity(0))
    if len(cores)!=26:raise ValueError('Original26 queue CPU cores required')
    output=a.output;output.mkdir(parents=True,exist_ok=False)
    def interrupted(number,frame):raise InterruptedError('Isolated worker signal '+str(number))
    for number in (signal.SIGTERM,signal.SIGINT):signal.signal(number,interrupted)
    report=dict(passed=False,goal_average_qualified=False,backend_restored=False,
        scope='One actual queue admission; scoped backend10 cooperative disable/restore. Original counter600 and current-only cold17 worker commands and arithmetic preserved. No model/adapter/Adam binaries.')
    try:
        with pause_backend(BackendAPI(),output,approved=approved):
            run_stage('small_sft62_row_journal_counters.py',[
                '--output',output/'counter600','--extension',a.extension,'--build',a.build],cores)
            measurement=json.loads((output/'counter600/measurement.json').read_text())
            report.update(goal_average_qualified=measurement['goal_average_qualified'],
                measurement=str(output/'counter600/measurement.json'))
            if not report['goal_average_qualified']:
                raise ValueError('Actual complete full-counter conservative600 average did not exceed62')
            run_stage('small_sft62_row_journal_cold.py',[
                '--output',output/'cold17','--extension',a.extension],cores)
            cold=json.loads((output/'cold17/result.json').read_text())
            if not cold['passed']:raise ValueError('Fresh both-seed cold17 costs did not pass')
            report['cold_result']=str(output/'cold17/result.json')
        report.update(passed=True,backend_restored=True)
    except BaseException as error:
        report['error']=repr(error)
        raise
    finally:
        isolation=output/'backend-isolation.json'
        if isolation.exists():report['backend_restored']=json.loads(isolation.read_text())['restored']
        write(output/'result.json',report)


if __name__=='__main__':main()

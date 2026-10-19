"""One owned full-model query-selection qualification container."""
import argparse,hashlib,json,os,subprocess,time,traceback
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text());output=args.output.resolve();output.mkdir(exist_ok=False)
    container=None;result=dict(closed=False,passed=False);began=time.monotonic()
    try:
        launch_path=output.parent/'launch.json'
        for _ in range(250):
            if launch_path.exists():break
            time.sleep(.02)
        launch=json.loads(launch_path.read_text())
        assert launch['pid']==os.getpid() and launch['gpus']==[plan['gpu']] and launch['uuids']==[plan['uuid']]
        for path,digest in plan['sources'].items():
            with Path(path).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,path
        durable=output/'probe';durable.mkdir();(durable/'tmp').mkdir();(durable/'cache').mkdir()
        command=['docker','create','--name',plan['label'],'--label','gemma-swe.gspo-probe='+plan['label'],'--pull','never','--runtime','runc','--gpus','"device='+plan['uuid']+'"','--network','none','--read-only','--memory','48g','--memory-swap','48g','--cpus','2','--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),'--pids-limit','256','--cap-drop','ALL','--user',str(os.getuid())+':'+str(os.getgid()),'--group-add',str(os.getgid()),'--security-opt','no-new-privileges','--log-driver','none','--workdir','/output']
        for source,target,readonly in [(durable,'/output',False),(plan['runtime'],'/env',True),(plan['source_dir'],'/input',True),(args.plan.resolve(),'/plan.json',True),(plan['input'],plan['input'],True),(plan['model_path'],plan['model_path'],True)]:
            command+=['--mount','type=bind,source='+str(source)+',target='+str(target)+(',readonly' if readonly else '')]
        env=dict(CUDA_VISIBLE_DEVICES=plan['uuid'],NVIDIA_VISIBLE_DEVICES=plan['uuid'],NVIDIA_DRIVER_CAPABILITIES='compute,utility',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='/input',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TMPDIR='/output/tmp',XDG_CACHE_HOME='/output/cache',TRITON_CACHE_DIR='/output/cache/triton',UNSLOTH_COMPILE_LOCATION='/output/cache/unsloth',TORCHINDUCTOR_CACHE_DIR='/output/cache/inductor',CUDA_CACHE_PATH='/output/cache/cuda',HF_HUB_OFFLINE='1',UNSLOTH_RETURN_LOGITS='1')
        for k,v in env.items():command+=['-e',k+'='+v]
        command+=['--entrypoint','/usr/bin/timeout',plan['image'],'--signal=TERM','--kill-after=10s','600s','/env/venv/bin/python','-B','/input/worker.py','--plan','/plan.json']
        container=subprocess.check_output(command,text=True,timeout=30).strip()
        with (output/'consumer.log').open('x') as log:
            process=subprocess.run(['docker','start','-a',container],stdout=log,stderr=subprocess.STDOUT,timeout=625)
        result['exit_code']=process.returncode
        worker=json.loads((durable/'result.json').read_text());result['passed']=process.returncode==0 and worker['passed'] and worker['closed']
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    finally:
        if container:
            state=json.loads(subprocess.check_output(['docker','inspect',container],text=True,timeout=10))[0]
            assert state['Config']['Labels']['gemma-swe.gspo-probe']==plan['label']
            if state['State']['Running']:subprocess.run(['docker','stop','-t','10',container],check=True,timeout=25,stdout=subprocess.DEVNULL)
            subprocess.run(['docker','rm',container],check=True,timeout=15,stdout=subprocess.DEVNULL)
        result.update(closed=True,seconds=time.monotonic()-began)
        (output/'controller.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())

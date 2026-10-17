"""Quiet local successor chain: screens, then900s per arm; never starts2h."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from prepare import ARTIFACTS, HERE, ROOT, prepare
from protocol import sha, write

sys.path.insert(0, str(HERE.parent))
import gpu_queue


def run():
    lock = (ARTIFACTS/'campaign.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path = ARTIFACTS/'campaign.json'
    state = dict(pid=os.getpid(), phase='preparing', scope='900s per arm, no automatic2h',
                 source_sha256={str(p):sha(p) for p in HERE.glob('*.py')}, jobs=[])
    write(state_path,state)

    def stage(name, arm='unsloth', pilot=0, initial=None, oracle=None, match_step=None):
        label = 'small-sft-notebook-'+name+'-20261014-v2'
        directory = ARTIFACTS/label
        if not directory.exists():
            prepare(label,arm,pilot,initial,oracle,match_step)
        job = gpu_queue.DEFAULT_QUEUE/'jobs'/label
        if not job.exists():
            gpu_queue.enqueue(gpu_queue.DEFAULT_QUEUE,json.loads((directory/'queue.json').read_text()))
        state.update(phase='waiting for '+label)
        state['jobs'].append(str(job));write(state_path,state)
        while not (job/'receipt.json').exists():
            time.sleep(30)
        receipt = json.loads((job/'receipt.json').read_text())
        controller_path = job/'worker/controller.json'
        controller = json.loads(controller_path.read_text()) if controller_path.exists() else {}
        result_path = job/'worker/consumer/run/result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        if receipt['exit_code'] != 0 or not controller.get('passed') or not result.get('passed') or not result.get('closed'):
            raise RuntimeError('Stage failed; inspect retained receipt/consumer.log: '+str(job))
        return job,result

    try:
        baseline_pilot,_ = stage('unsloth-pilot3',pilot=3)
        initial = str(baseline_pilot/'worker/consumer/run/initial-adapter.safetensors')
        candidate_pilot,pilot = stage('optimized-pilot3','optimized',3,initial)
        if not any(r['new_gradient_update'] for r in pilot['steps']):
            raise ValueError('Candidate pilot did not make a genuine learner update')
        stage('optimized-oracle','optimized',initial=initial,
              oracle=str(candidate_pilot/'worker/consumer/run'))
        baseline,control = stage('unsloth-900s',initial=initial)
        candidate,_ = stage('optimized-900s','optimized',initial=initial,
                            match_step=control['steps'][-1]['step'])
        state['phase']='reading closed comparison';write(state_path,state)
        from readout import compare,load
        report=compare(load(baseline),load(candidate))
        write(ARTIFACTS/'comparison.json',report)
        from plot import export
        export(report,ARTIFACTS/'figures')
        state.update(phase='complete15min pilot; awaiting user assessment before any2h run',
            pilot_quality_passed=report['pilot_quality_passed'],report=str(ARTIFACTS/'comparison.json'),
            figures=str(ARTIFACTS/'figures'))
        write(state_path,state)
    except BaseException as error:
        state.update(phase='failed; retained evidence requires investigation',error=type(error).__name__+': '+str(error))
        write(state_path,state)
        raise


if __name__=='__main__':
    run()

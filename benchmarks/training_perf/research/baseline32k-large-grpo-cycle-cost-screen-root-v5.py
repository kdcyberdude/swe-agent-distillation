"""Prepare the actual native first-wave diagnostic; root alone admits GPU work."""
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-root-v4')
worker = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v5')
HERE = prior.HERE
helpers = prior.namespace
link = helpers['link']


def read(path):
    value = helpers['read'](path)
    if Path(path) == HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-TEMPLATE-v1.json':
        value['operation'] = worker.operation()
    return value


def write(path, value):
    if path == worker.PREP:
        controller = HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v5.py'
        value.update(worker=link(worker.__file__),controller=link(controller),
            actual_learner_PREP_path=str(worker.PREP),actual_learner_AP_path=str(worker.AP),
            job_label='baseline32k-large-grpo-original-first-parallel-wave-cost-screen-v5',
            decision='Measure actual native first parallel wave: six real calls with original complete K6 q/advantages/all93395action normalization, loss x6 and one final GPU AVG. No Adam; scope differs from prior single-call diagnostics and cannot establish a before/after speedup.',
            cost_decision='Bounded first actual native six-real parallel wave; determine q parity, actual phase timings and220partial gradients before admitting longer native learner. No presumed serial scheduling or parallel-candidate gain.')
        value['command'][1]=str(controller)
        value['original_update']['output']=str(worker.ROOT/'benchmarks/results/training_perf/large-grpo-first-parallel-wave-diagnostic-v5')
        old=HERE/'baseline32k-large-grpo-cycle-worker-v1.py'
        assert value['source_sha256'][str(old)]=='6ffff2111f0903d1e4dc4351d59b7664e688e0af65fd1e87ebd3d43046e8e352'
        assert link(old)['sha256']=='0011cb6c967950823314fa7d4048b941808386b41ba9cdfe25df822613f04394'
        previous=helpers['read'](HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v4.json')
        value['source_pin_repair']=previous['source_pin_repair']
        value['interface_repair']=previous['interface_repair']
        value['preparation_contract_repair']=previous['preparation_contract_repair']
        value['actual_native_schedule_proof']=link(HERE/'baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v5.json')
        value['passive_temporal_observation'].update(scope='Actual first native six-real wave; correct flat-index/rank/length/action metadata, original passive host brackets and scoped diagnostic CUDA fences.',
            original_schedule_only_first_round_executed=True,
            averaging='No sustained MFU/whole-cycle qualification; actual native parallel scheduling already exists, no candidate speedup claim.')
        sources=[old,Path(__file__),Path(worker.__file__),controller,
            HERE/'baseline32k-large-grpo-cycle-resident-v3.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v5.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-actual-schedule-CPUproof-v5.json',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v5.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v5.json']
        sources += [HERE/f'baseline32k-large-grpo-cycle-cost-screen-{part}-v{version}.py'
            for part in ('worker','controller','root') for version in (2,3,4)]
        sources += [HERE/f'baseline32k-large-grpo-cycle-cost-screen-PREP-v{version}.json' for version in (1,2,3,4)]
        value['source_sha256'].update({str(item):link(item)['sha256'] for item in sources})
    return helpers['write'](path,value)


def route_import(name):
    return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)


namespace=dict(helpers,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
constants=prior.admit.__code__.co_consts
replacements={'root-review-v4.json':'root-review-v5.json','manifest-v4.json':'manifest-v5.json'}
assert all(constants.count(value)==1 for value in replacements)
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in constants))
admit=FunctionType(code,namespace,prior.admit.__name__)
if __name__=='__main__':
    parser=prior.prior.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        control=prior.prior
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(2*2**30,2*2**30));control.signal.alarm(90)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))

"""Append-only worker interface repair; source-pin repair and K6 remain exact."""
import argparse
import os
from pathlib import Path
import resource
import signal
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-root-v2')
worker = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v3')
HERE = prior.HERE


def write(path, value):
    if path == worker.PREP:
        old = HERE / 'baseline32k-large-grpo-cycle-worker-v1.py'
        assert value['source_sha256'][str(old)] == '6ffff2111f0903d1e4dc4351d59b7664e688e0af65fd1e87ebd3d43046e8e352'
        actual = prior.prior.link(old)
        assert actual['sha256'] == '0011cb6c967950823314fa7d4048b941808386b41ba9cdfe25df822613f04394'
        assert str(old) not in {str(Path(module.__file__).resolve()) for module in tuple(prior.prior.sys.modules.values())
            if getattr(module, '__file__', None)}
        controller = HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v3.py'
        value.update(worker=prior.prior.link(worker.__file__), controller=prior.prior.link(controller),
            actual_learner_PREP_path=str(worker.PREP), actual_learner_AP_path=str(worker.AP),
            job_label='baseline32k-large-grpo-original-first-segment-cost-screen-v3')
        value['command'][1] = str(controller)
        value['original_update']['output'] = str(worker.ROOT / 'benchmarks/results/training_perf/large-grpo-first-segment-diagnostic-v3')
        sources = [old, Path(worker.__file__), controller, Path(__file__), Path(prior.__file__),
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v2.py',
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v2.py',
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v1.json',
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v2.json',
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3.py',
            HERE / 'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3.json']
        value['source_sha256'].update({str(item): prior.prior.link(item)['sha256'] for item in sources})
        value['source_pin_repair'] = dict(path=str(old), unused_ancestor_not_imported=True,
            old_sha256='6ffff2111f0903d1e4dc4351d59b7664e688e0af65fd1e87ebd3d43046e8e352',
            current_committed_sha256=actual['sha256'], mathematical_body_changed=False,
            failed_PREP_retained=prior.prior.link(HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v1.json'))
        value['interface_repair'] = dict(original_controller_worker_attributes=[
            'AP', 'ROOT', 'admission', 'load', 'read', 'require', 'sha', 'write'],
            missing_exports_restored=['load', 'read', 'require', 'sha', 'write'],
            mathematical_body_changed=False,
            failed_PREP_retained=prior.prior.link(HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v2.json'))
    return prior.prior.write(path, value)


def route_import(name):
    return worker if name == 'baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)


namespace = dict(prior.namespace, __import__=route_import, write=write)
prepare = FunctionType(prior.prepare.__code__, namespace, prior.prepare.__name__)
constants = prior.admit.__code__.co_consts
replacements = {'root-review-v2.json': 'root-review-v3.json', 'manifest-v2.json': 'manifest-v3.json'}
assert all(constants.count(item) == 1 for item in replacements)
code = prior.admit.__code__.replace(co_consts=tuple(replacements.get(item, item)
    if isinstance(item, str) else item for item in constants))
admit = FunctionType(code, namespace, prior.admit.__name__)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', type=Path)
    action.add_argument('--admit', action='store_true')
    args = parser.parse_args()
    if args.prepare is None and not args.admit:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        assert os.sched_getaffinity(0) == ({45} if args.prepare else {46})
        resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
        signal.alarm(60)
        print(prior.prior.json.dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))

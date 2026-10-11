"""Bind the fully original-verified contract-v2 handoff to unchanged diagnostic."""
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-root-v3')
worker = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v4')
HERE = prior.HERE
link = prior.namespace['link']
replacements = {
    'baseline32k-large-grpo-cycle-cost-screen-controller-v3.py': 'baseline32k-large-grpo-cycle-cost-screen-controller-v4.py',
    'baseline32k-large-grpo-original-first-segment-cost-screen-v3': 'baseline32k-large-grpo-original-first-segment-cost-screen-v4',
    'benchmarks/results/training_perf/large-grpo-first-segment-diagnostic-v3': 'benchmarks/results/training_perf/large-grpo-first-segment-diagnostic-v4',
    'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3.py': 'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v4.py',
    'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3.json': 'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v4.json',
}
constants = prior.write.__code__.co_consts
assert all(constants.count(value) == 1 for value in replacements)
code = prior.write.__code__.replace(co_consts=tuple(replacements.get(value, value)
    if isinstance(value, str) else value for value in constants))
original_write = FunctionType(code, dict(prior.write.__globals__, worker=worker, __file__=__file__), prior.write.__name__)


def write(path, value):
    if path == worker.PREP:
        directory = HERE / 'baseline32k-large-grpo-cycle-parent-complete-handoff-v2'
        assert Path(value['original_update']['provenance']) == directory / 'prepared_provenance.json'
        result = prior.namespace['read'](directory / 'handoff_result.json')['current_contract_repair']
        assert result['complete_original_verify_preparation_passed'] and result['complete_original_validate_rollouts_passed']
        value['preparation_contract_repair'] = result
        value['source_sha256'][str(Path(prior.__file__).resolve())] = link(prior.__file__)['sha256']
        value['source_sha256'][str(HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v3.py')] = link(HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v3.py')['sha256']
        value['source_sha256'][str(HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v3.py')] = link(HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v3.py')['sha256']
    return original_write(path, value)


def route_import(name):
    return worker if name == 'baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)


namespace = dict(prior.namespace, __import__=route_import, write=write)
prepare = FunctionType(prior.prepare.__code__, namespace, prior.prepare.__name__)
constants = prior.admit.__code__.co_consts
replacements = {'root-review-v3.json': 'root-review-v4.json', 'manifest-v3.json': 'manifest-v4.json'}
assert all(constants.count(value) == 1 for value in replacements)
code = prior.admit.__code__.replace(co_consts=tuple(replacements.get(value, value)
    if isinstance(value, str) else value for value in constants))
admit = FunctionType(code, namespace, prior.admit.__name__)

if __name__ == '__main__':
    parser=prior.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if args.prepare is None and not args.admit:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert prior.os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        assert prior.os.sched_getaffinity(0) == ({45} if args.prepare else {46})
        prior.resource.setrlimit(prior.resource.RLIMIT_AS,(2*2**30,2*2**30));prior.signal.alarm(90)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))

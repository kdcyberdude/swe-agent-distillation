"""Reproduce the real nested namespace failure without initializing training."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import types

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-grouped-training-binding-resume-20261009-'


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    signal.alarm(90)
    sys.path.insert(0, str(HERE))
    events, results = [], {}

    class ReachedOriginalInitializer(Exception):
        pass

    def init_policy(policy, base):
        events.append('original_init')
        raise ReachedOriginalInitializer()

    def setup(original, factory):
        events.append('original_setup')
        return types.SimpleNamespace(init_policy=init_policy)

    names = ('qat_bf16_recomputed_policy_v1',
             'sft31_row_first_loader_facade_resume_20261009_v1')
    saved = {name: sys.modules.get(name) for name in names}
    rank = os.environ.get('LOCAL_RANK')
    os.environ['LOCAL_RANK'] = '0'
    sys.modules[names[0]] = types.ModuleType(names[0])
    loader = types.ModuleType(names[1])
    loader.setup = setup
    sys.modules[names[1]] = loader
    try:
        for version in (1, 2):
            events.clear()
            path = HERE / (PREFIX + f'worker-v{version}.py')
            spec = importlib.util.spec_from_file_location(f'root_nested_v{version}', path)
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            prior = worker.original.load_prior()
            prior.factory, prior.policy, prior.base = 'factory', 'meta_policy', 'base'
            worker.load_prior = lambda: prior
            worker.admission = lambda path: {'earned_initializer_state_proof': 'unchanged'}
            worker.read = lambda path: {'token': 'bounded-source-proof'}
            worker.write = lambda *args: None
            # Only replace the GPU-heavy main body. The actual outer run,
            # nested initializer and two namespace constructions execute.
            worker.route_main_source = lambda source: (
                'def main():\n    _row_only_init_policy(factory,policy,base)\n')
            worker._ACTIVE_INSTALL = lambda policy: events.append('grouped_install')
            try:
                worker.run('candidate', Path('/root_owned_virtual_output'))
            except NameError as error:
                assert version == 1 and '_install_grouped_policy' in str(error)
                results['v1'] = dict(reproduced_original_NameError=True, events=list(events))
            except ReachedOriginalInitializer:
                assert version == 2
                assert events == ['original_setup', 'grouped_install', 'original_init']
                results['v2'] = dict(installer_resolves_in_actual_nested_globals=True,
                                     original_initializer_reached=True, events=list(events))
            else:
                raise AssertionError('Expected deliberate pre-FSDP stop')
            worker._ACTIVE_INSTALL = None
        assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        if rank is None:
            os.environ.pop('LOCAL_RANK', None)
        else:
            os.environ['LOCAL_RANK'] = rank
    paths = [Path(__file__), *(HERE / (PREFIX + f'worker-v{v}.py') for v in (1, 2))]
    pins = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    result = dict(schema='actual_compiled_outer_run_nested_initializer_namespace_regression_v2',
                  verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  results=results, source_sha256=pins,
                  scope='Actual outer run, original nested initializer and two namespaces. '
                        'GPU-heavy main replaced with minimal call site; original initializer '
                        'reached and deliberately stops before FSDP. No framework/GPU/payload.',
                  CPU_affinity=sorted(os.sched_getaffinity(0)), AS_limit_bytes=512 << 20)
    (HERE / (PREFIX + 'nested-namespace-source-proof-v2.json')).write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()

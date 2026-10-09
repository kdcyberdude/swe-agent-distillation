"""Small stdlib interface/source proof; no actor, tensor, service or GPU execution."""
import ast
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_decode_graph_cycle_runtime_resume_20261008 as runtime
import e2b_decode_graph_cycle_admission_resume_20261008 as admission
import e2b_decode_graph_cycle_worker_resume_20261008 as worker


def main():
    began = time.monotonic()
    checks = []

    def check(name, value):
        if not value:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, call):
        try:
            call()
        except (ValueError, AssertionError, KeyError):
            checks.append(name)
        else:
            raise AssertionError(name + ' accepted')

    code, seams = runtime.module_source()
    restored = code
    for before, after in reversed(seams):
        check('unique inverse ' + before[:45], restored.count(after) == 1)
        restored = restored.replace(after, before)
    check('all3 observation seams restore original bytes and AST', restored == runtime.SOURCE.read_text()
          and ast.dump(ast.parse(restored)) == ast.dump(ast.parse(runtime.SOURCE.read_text())))
    rng = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == 'rng_states')
    scope = {'require': runtime.require, 'hashlib': hashlib, '_allowed_seeds': runtime.ALLOWED_SEEDS}
    exec(compile(ast.Module(body=[rng], type_ignores=[]), '<represented CPU RNG stand-in>', 'exec'), scope)

    class State:
        device, dtype = 'cpu', 'torch.uint8'
        def numel(self): return 8
        def numpy(self): return b'original'

    class Generator:
        def __init__(self, seed): self.seed = seed
        def get_state(self): return State()
        def initial_seed(self): return self.seed

    for seed in runtime.ALLOWED_SEEDS:
        value = scope['rng_states'](SimpleNamespace(generators={0: Generator(seed)}), seed)
        check('actual original seed ' + str(seed), value[0]['initial_seed'] == seed
              and value[0]['state_sha256'] == hashlib.sha256(b'original').hexdigest())
    rejects('wrong actual request seed rejected', lambda: scope['rng_states'](SimpleNamespace(generators={0: Generator(731731)}), 731732))
    rejects('seed outside original K6 rejected', lambda: scope['rng_states'](SimpleNamespace(generators={0: Generator(4)}), 4))
    rejects('multiple RNG rows rejected', lambda: scope['rng_states'](SimpleNamespace(generators={0: Generator(731731), 1: Generator(731731)}), 731731))

    class Base:
        def e2b_decode_graph_head(self): return {'enforce_eager': False}
        def e2b_begin_distribution_witness(self, *args):
            self.args = args
            return {'armed': True}
        def e2b_take_distribution_witness(self, request_id): return {'request_id': request_id}

    outer = next(node for node in ast.parse(Path(runtime.__file__).read_text()).body if isinstance(node, ast.If))
    cls = next(node for node in outer.body if isinstance(node, ast.ClassDef))
    scope = {'BaseGraphWitness': Base, 'binding': runtime.binding, '__name__': 'CPU_standin'}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<five-argument native delegate>', 'exec'), scope)
    instance = scope['GraphCycleWitness']()
    args = ('request', 'a' * 64, 'alias', '/adapter', 512)
    observed = instance.e2b_begin_distribution_witness(*args)
    check('production5 delegates original6 once unchanged', instance.args == (*args, 'original') and observed['armed'])
    check('begin actual source binding retained', observed['graph_cycle_binding'] == runtime.binding())
    check('take actual source binding retained', instance.e2b_take_distribution_witness('request')['graph_cycle_binding'] == runtime.binding())
    check('head actual eagerFalse is not relabeled', instance.e2b_cycle_runtime_witness_v1()['enforce_eager'] is False)

    base = json.loads(admission.BASE.read_text())
    packet = copy.deepcopy(base)
    flags = packet['actor_overrides']
    flags[flags.index('--worker-extension-cls') + 1] = runtime.CLASS
    flags.remove('--enforce-eager')
    flags.extend(['--compilation-config', json.dumps(admission.GRAPH_CONFIG, separators=(',', ':'))])
    packet['actor_extra_environment'].update(E2B_GRAPH_CYCLE_WORKER='1', E2B_DECODE_GRAPH_ARM='graph',
        VLLM_USE_BREAKABLE_CUDAGRAPH='0', VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS='1')
    packet.update(graph_cycle_binding=runtime.binding(),
                  graph_actor_qualification={'path': str(admission.GRAPH_PROOF), 'sha256': admission.GRAPH_PROOF_SHA})
    projected = admission.normalized(packet)
    check('recipe validation projection exactly3 fields', {k for k in set(projected) | set(packet) if projected.get(k) != packet.get(k)}
          == {'actor_overrides', 'actor_extra_environment', 'graph_recipe_validation_projection'})
    check('recipe projection leaves actual packet untouched', packet['actor_overrides'] != base['actor_overrides'])
    check('nested source facade projection idempotent', admission.normalized(projected) == projected)
    nested = copy.deepcopy(projected)
    nested['actor_overrides'][nested['actor_overrides'].index('--worker-extension-cls') + 1] = 'e2b_cycle_runtime_witness_v1.CycleWitness'
    check('exact original normalize_observer nested head facade', admission.normalized(nested) == projected)
    for field, change in (('seeds', [731731] * 6), ('graph_cycle_binding', {}),
                          ('actor_overrides', base['actor_overrides']), ('actor_extra_environment', base['actor_extra_environment'])):
        altered = copy.deepcopy(packet); altered[field] = change
        rejects('bad actual ' + field, lambda p=altered: admission.normalized(p))

    def witness(seed, decode=True):
        count = 2 if decode else 1
        forwards, wrappers, rng = [], [], []
        for index in range(count):
            mode = 'NONE' if index == 0 else 'FULL'
            desc = {'num_tokens': 10 if index == 0 else 1, 'num_reqs': 1, 'uniform': True,
                    'has_lora': True, 'num_active_loras': 2}
            forwards.append({'model_call_index': index, 'request_id': 'native', 'num_reqs': 1,
                'lora_id': 1, 'active_lora_ids': [1], 'computed_tokens': 0 if index == 0 else 10,
                'prompt_tokens': 10, 'runtime_mode': mode, 'descriptor': desc})
            wrappers.append({'model_call_index': index, 'runtime_mode': mode, 'wrapper_mode': 'FULL',
                'descriptor': desc, 'entry_graph_existed': index > 0, 'actual_replay_calls': int(index > 0),
                'input_tensor_addresses': {'ids': 123}})
            state = [{'row': 0, 'initial_seed': seed, 'state_bytes': 8, 'state_sha256': 'a' * 64}]
            rng.append({'model_call_index': index, 'sampler_call_index': index,
                'before': state, 'after': state, 'native_sampler_called_once': True})
        screen = runtime.sha(HERE / 'e2b_batched_sampler_observer_resume_20261008.py')
        return {'graph_cycle_binding': runtime.binding(), 'observer_arm': 'original',
            'committed_observer_sha256': screen, 'observer_source_sha256': screen,
            'sampling_model_or_reward_arithmetic_changed': False,
            'steps': [{'actual_sampling_seed': seed, 'sampler_call_index': i, 'raw_model_logprob': -.5,
                       'raw_FP32_logits_sha256': 'b' * 64} for i in range(count)],
            'discarded_prefill_steps': [], 'all_sampled_calls_recorded': count,
            'internal_engine_request_id': 'native',
            'decode_graph_observation': {'arm': 'graph', 'source_sha256': runtime.SOURCE_SHA,
                'observer_changes_rng_or_model_arithmetic': False, 'observed_tensor_clones': 0,
                'model_forward_restored': True, 'wrapper_call_restored': True, 'replay_restored': True,
                'native_sampler_restored': True, 'forwards': forwards, 'wrappers': wrappers, 'RNG': rng,
                'actual_replay_calls': count - 1}}

    for seed in runtime.ALLOWED_SEEDS:
        observed = witness(seed)
        value = admission.project_witness(observed)
        check('actual graph source/RNG/prefill/decode seed ' + str(seed), admission.graph_observation(observed)['actual_replays'] == 1)
        check('ONE density identity leaf only seed ' + str(seed),
              [k for k in value if value[k] != observed[k]] == ['committed_observer_sha256'])
    check('one-token activation0 replay valid', admission.graph_observation(witness(731731, False))['actual_replays'] == 0)
    for name, mutate in (
            ('wrong raw observer identity', lambda w: w.update(committed_observer_sha256='0' * 64)),
            ('wrong actual seed', lambda w: w['steps'][0].update(actual_sampling_seed=4)),
            ('configuredFULL no native replay', lambda w: w['decode_graph_observation']['wrappers'][1].update(actual_replay_calls=0)),
            ('activeLoRA key changed', lambda w: w['decode_graph_observation']['forwards'][1]['descriptor'].update(num_active_loras=1)),
            ('method restoration absent', lambda w: w['decode_graph_observation'].update(native_sampler_restored=False)),
            ('RNG source mismatched', lambda w: w['decode_graph_observation']['RNG'][1]['after'][0].update(initial_seed=3))):
        value = witness(731731); mutate(value)
        rejects(name, lambda w=value: admission.project_witness(w))

    ready = worker.prepared()
    check('actual prepared path no framework or services', not any(n in sys.modules for n in ('torch', 'vllm', 'numpy', 'pynvml')))
    check('actual collector script routes new defaultoff worker', ready.main.__globals__['__file__'] == str(Path(worker.__file__).resolve()))
    check('actual learner routes new source facade', ready.main.__globals__['LEARNER'] == worker.LEARNER)
    globals_ = ready.main.__globals__
    previous_tree, previous_sample, previous_stop = globals_['owner'].tree, globals_['owner'].sample, globals_['stop_process']
    with tempfile.TemporaryDirectory() as directory:
        events = []
        class Parent:
            def __init__(self):
                self.actor = SimpleNamespace(pid=123, returncode=None)
                self.actor.poll = lambda: self.actor.returncode if self.actor else 0
                self.roles = {123: list(range(8))}; self.pid_roles = {(123, 4): list(range(8))}
                self.output = Path(directory); self.runtime_packet = Path(directory) / 'packet.json'; self.phases = []
                self.group = Path(directory) / 'fresh-group.json'
            @contextmanager
            def energy_phase(self, phase):
                events.append('begin:' + phase); yield; events.append('end:' + phase)
            def gate(self): events.append('gate')
            def spawn(self, command, cores, gpu, phase):
                check('owned actor closed before ' + phase, self.actor is None)
                check('unchanged learner route/caps ' + phase, command[1] == str(worker.LEARNER) and cores == list(range(8, 12)) and gpu == 2)
                (self.output / phase).mkdir()
                (self.output / phase / 'learner-result.json').write_text('{"original": true}')
                return phase
            def wait(self, process, seconds, phase): check('original120s learner bound ' + phase, seconds == 120)
        globals_['owner'].tree = lambda _: {123: {'ticks': 4}}
        globals_['owner'].sample = lambda _: {'gpus': {0: {'owners': []}}}
        globals_['stop_process'] = lambda actor, known: setattr(actor, 'returncode', -15)
        try:
            for phase in ('update', 'restore'):
                parent = Parent()
                check('unchanged learner result delegate ' + phase, ready.Parent._learner_phase(parent, phase) == {'original': True})
                check('explicit actor closure receipt ' + phase, parent.phases[0]['no_model_overlap'] and parent.phases[0]['GPU0_owned_actor_absent'])
        finally:
            globals_['owner'].tree, globals_['owner'].sample, globals_['stop_process'] = previous_tree, previous_sample, previous_stop
    check('defaultoff actual CLI', json.loads(subprocess.check_output([sys.executable, '-S', worker.__file__], text=True))['GPU_calls'] == 0)
    check('no framework imports at proof end', not any(n in sys.modules for n in ('torch', 'vllm', 'numpy', 'pynvml')))
    result = {'schema': 'e2b_graph_fullcycle_CPU_source_interface_proof_v1', 'status': 'PASS',
        'checks_pass': len(checks), 'checks': checks, 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'affinity': sorted(os.sched_getaffinity(0)), 'frameworks_imported': False,
        'GPU_calls': 0, 'services_started': 0, 'future_outcomes_read': False,
        'scope': 'Actual defaultoff/prepared paths, original source inverse and tiny CPU stand-ins. No graph numerical/wholecycle runtime qualification inherited.',
        'source_sha256': {str(Path(module.__file__).resolve()): runtime.sha(module.__file__) for module in (runtime, admission, worker)},
        'proof_source_sha256': runtime.sha(__file__)}
    require = runtime.require
    require(result['wall_seconds'] <= 120 and result['peak_RSS_bytes'] <= 2 * 2 ** 30
            and len(os.sched_getaffinity(0)) <= 2, 'Proof resource bounds exceeded')
    output = HERE / 'e2b-decode-graph-cycle-resume-20261008-CPU-proof-v2.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({'status': result['status'], 'checks_pass': len(checks), 'seconds': result['wall_seconds']}))


if __name__ == '__main__':
    main()

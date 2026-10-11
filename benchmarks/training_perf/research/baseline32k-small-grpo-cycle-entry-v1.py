"""Default-off provisional 32K K6 baseline over the original actual-q lifecycle.

Only the task/snapshot, learner binding, combined-token cap and explicit time
bounds change. Original actor, seeds, tools, rewards, skips, objective, Adam,
export/reload and ownership checks remain. Whole-policy quality is unqualified.
"""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType, ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'
OPTIN = 'BASELINE32K_SMALL_GRPO_ROOT_ADMITTED'
TASK = 'fastapi_9425'
ACTOR = 'default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'
LEARNER = 'BF16_body_compact_FP32_sharedKV_attention_chunked_MLP_FP32_selected_head_baseline32k_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    path = HERE / name
    spec = importlib.util.spec_from_file_location('_baseline32k_' + path.stem.replace('-', '_'), path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def change(code, pairs):
    original = code
    for before, after in pairs:
        require(code.count(before) == 1, 'Unique original source seam required: ' + before)
        code = code.replace(before, after, 1)
    inverse = code
    for before, after in reversed(pairs):
        require(inverse.count(after) == 1, 'Unique source inverse required')
        inverse = inverse.replace(after, before, 1)
    require(inverse == original, 'Whole original source inverse failed')
    ast.parse(code)
    return code


def admission_module():
    provider = HERE/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py'
    import hashlib
    require(hashlib.sha256(provider.read_bytes()).hexdigest() ==
        '1285033878f083dd15b06bbd4ae8494bfbcf433a499ae36bb1123cacb93128c3', 'Current provider changed')
    code = change(provider.read_text(), [
        ("PREFIX = 'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-'", 'PREFIX = ' + repr(PREFIX)),
        ("ROOT_OPTIN = 'E2B_ORIGINAL_K6_CURRENT_ROOT_ADMITTED'", 'ROOT_OPTIN = ' + repr(OPTIN)),
        ("authority['schema'] == 'e2b_original_K6_current_boot_full_cycle_authority_v1'",
            "authority['schema'] == 'baseline32k_small_GRPO_full_cycle_authority_v1'"),
        ("prep['schema'] == 'e2b_original_K6_current_boot_full_cycle_source_preparation_v1'",
            "prep['schema'] == 'baseline32k_small_GRPO_source_preparation_v1'"),
        ('expires-issued <= 1260*10**9', 'expires-issued <= 3660*10**9')])
    module = ModuleType('_baseline32k_current_admission')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(code, str(provider)+':baseline32k', 'exec'), module.__dict__)
    old_protected = module.protected

    def protected(packet):
        value = old_protected(packet)
        binding = value.pop('baseline_binding', None)
        if binding is not None:
            require(binding == packet['baseline_binding'] and value['task_id'] == TASK
                and value['learner_sequence_max'] == 32768
                and [value[k] for k in ('parent_timeout_seconds', 'update_timeout_seconds', 'restore_timeout_seconds')]
                    == [3300, 900, 180]
                and value['rollout_budget']['parent_timeout_seconds'] == 3300,
                'Explicit new task/cap/phase-budget binding required')
            original = module.original_packet()
            for key in ('task_id', 'learner_sequence_max', 'parent_timeout_seconds',
                        'update_timeout_seconds', 'restore_timeout_seconds', 'rollout_budget'):
                value[key] = copy.deepcopy(original[key])
            value['identity']['snapshot_sha256'] = original['identity']['snapshot_sha256']
        return value

    original_gate = module.authority_gate

    def authority_gate(packet, authority, content, prep, original, **kwargs):
        binding = packet['baseline_binding']
        require(binding == authority['baseline_binding'] == prep['baseline_binding']
            and binding['actor_arithmetic'] == ACTOR and binding['learner_arithmetic'] == LEARNER
            and binding['numerical_qualified'] is False and binding['pilot_quality_qualified'] is False
            and binding['broader_quality_qualified'] is False, 'Provisional learner status must stay explicit')
        from e2b_next_TRAIN31_group_resume_20261009_v1 import task_gate
        task_gate(packet)
        for ref in binding['evidence'].values():
            module.pinned(ref)
        return original_gate(packet, authority, content, prep, original, **kwargs)

    original_preflight_source = module.preflight_source

    def preflight_source():
        return change(original_preflight_source(), [
            ("packet['learner_sequence_max']==8192", "packet['learner_sequence_max']==32768"),
            ("len(segment['input_ids'])<=8192", "len(segment['input_ids'])<=32768"),
            ('bounded8192 learner required', 'explicit provisional32768 learner required'),
            ('Learner input exceeds diagnostic8192 ceiling', 'Learner input exceeds combined32768 ceiling')])

    module.protected, module.authority_gate, module.preflight_source = protected, authority_gate, preflight_source
    return module


def install(module, packet):
    admission, learner = module.install(packet)
    core = load('baseline32k-small-grpo-core-v1.py').create(enabled=True)
    from e2b_reboot_committed_sampler_resume_20261008 import validate_committed
    original_validate = core.validate_observed_density
    def validate(*args, **kwargs):
        validate_committed(kwargs['witness'])
        return original_validate(*args, **kwargs)
    core.validate_observed_density = validate
    learner.core = lambda: core
    original_write = learner.prepared_write

    def write(path, value):
        if Path(path).name in ('learner-result.json', 'arithmetic-context.json'):
            value = {**value, 'baseline_binding': packet['baseline_binding'],
                'actor_arithmetic_mode': ACTOR, 'learner_arithmetic_mode': LEARNER,
                'numerical_qualified': False, 'pilot_quality_qualified': False, 'broader_quality_qualified': False}
        original_write(path, value)

    learner._write = write
    return admission, learner


def collector_run(packet, attempt, output):
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    from e2b_next_TRAIN31_image_alias_resume_20261009_v1 import bind_runner
    from e2b_chat_capture_eight_request_resume_20261008 import binding, install_capture
    episode = HERE/'e2b_next_TRAIN31_episode_resume_20261009_v1.py'
    from e2b_offpolicy_admission_v1 import sha

    def original_collector():
        from e2b_public_episode_worker_v2 import prepared
        original = prepared()
        code = change(ast.get_source_segment((HERE/'e2b_public_episode_worker_v1.py').read_text(), next(n
            for n in ast.parse((HERE/'e2b_public_episode_worker_v1.py').read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'admission')),
            [("packet['task_id'] == 'fastapi_14301'", "packet['task_id'] == 'fastapi_9425'")])
        exec(compile(code, __file__+':collector-task31', 'exec'), vars(original))
        return original

    code = change(eight.collector_source(),
        [('    from e2b_public_episode_worker_v2 import prepared as original_collector\n',
            '    original_collector = _baseline_collector\n')])
    namespace = {**vars(eight.basis), 'EPISODE': episode, 'EPISODE_SHA': sha(episode),
        'episode_source': eight.episode_source, 'STEP_BUDGET_SOURCE': Path(eight.__file__),
        'CHAT_CAPTURE_SOURCE': Path(binding()['module']),
        'CHAT_CAPTURE_ROUTE': Path(output).parent/(Path(output).name+'-capture-route.json'),
        'install_capture': install_capture, 'bind_runner': bind_runner,
        '_baseline_collector': original_collector, '__file__': str(Path(__file__).resolve())}
    exec(compile(code, __file__+':original-eight-request-collector', 'exec'), namespace)
    return namespace['collector_run'](packet, attempt, output)


def bind_parent(runtime, packet):
    import e2b_next_TRAIN_collector_v2_resume_20261008 as task_provider
    import e2b_offpolicy_parent_v2 as parent_provider
    fn = runtime.admission
    for name in ('original_admission', 'original', 'original_admission',
                 'original_admission', 'original_admission'):
        cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        require(name in cells and isinstance(cells[name].cell_contents, FunctionType), 'Original admission route changed')
        fn = cells[name].cell_contents
    require(fn.__name__ == '<lambda>' and fn.__code__.co_freevars == ('namespace',), 'Original terminal changed')
    namespace = fn.__globals__
    terminal = namespace['admission']
    source = parent_provider.module_source().replace('e2b_prospective_offpolicy_parent_v2', 'e2b_prospective_offpolicy_parent_v3')

    def admission_code(code):
        from types import CodeType
        values = [x for x in compile(code, __file__+':admission', 'exec').co_consts
            if isinstance(x, CodeType) and x.co_name == 'admission']
        require(len(values) == 1, 'One terminal admission required')
        return values[0]

    require(task_provider.code_identity(admission_code(source)) == task_provider.code_identity(terminal.__code__),
        'Actual private admission differs from original')
    source = change(source, [
        ("packet['task_id']=='fastapi_14301'", "packet['task_id']=='fastapi_9425'"),
        ("packet['update_timeout_seconds']==packet['restore_timeout_seconds']==120",
            "packet['update_timeout_seconds']==900 and packet['restore_timeout_seconds']==180"),
        ("packet['parent_timeout_seconds']==1200", "packet['parent_timeout_seconds']==3300")])
    namespace['admission'] = FunctionType(admission_code(source), namespace, terminal.__name__)
    scope = runtime.main.__globals__
    scope['_offpolicy_collect'] = collector_run
    from e2b_offpolicy_parent_v1 import lifecycle_source
    tree = ast.parse(lifecycle_source())

    def function(name, pairs, class_name=None):
        nodes = tree.body if class_name is None else next(n.body for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == class_name)
        node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
        code = change(ast.get_source_segment(lifecycle_source(), node), pairs)
        exec(compile(code, __file__+':'+name, 'exec'), scope)
        return scope[name]

    function('docker_intent', [("+'-fastapi_14301'", "+'-fastapi_9425'")])
    # Preserve the existing role/session gate wrapper; replace only its one time constant.
    def constants(function, before, after):
        require(function.__code__.co_consts.count(before) == 1, 'Unique parent time constant required')
        code = function.__code__.replace(co_consts=tuple(after if x == before else x for x in function.__code__.co_consts))
        result = FunctionType(code, function.__globals__, function.__name__, function.__defaults__, function.__closure__)
        result.__kwdefaults__ = function.__kwdefaults__
        return result

    runtime.Parent.gate = constants(runtime.Parent.gate, 1170, 3270)
    runtime.Parent.run = constants(runtime.Parent.run, 1200, 3300)
    runtime.Parent._learner_phase = function('_learner_phase',
        [('self.wait(process, 120, phase)', "self.wait(process, self.packet[phase+'_timeout_seconds'], phase)")], 'Parent')
    previous_write = scope['_offpolicy_parent_write']

    def writer(path, value):
        if Path(path).name == 'full-cycle-parent.json':
            value = {**value, 'baseline_binding': packet['baseline_binding'],
                'learner_sequence_max': 32768, 'numerical_qualified': False,
                'pilot_quality_qualified': False, 'broader_quality_qualified': False,
                'scope': 'Original K6 actual-q cycle; 32768 combined cap, natural episode lengths; original rewards/skips and real update/export/reload/restore. Provisional compact/chunked learner.'}
        previous_write(path, value)

    scope['_offpolicy_parent_write'] = writer
    return runtime


def prepared(packet):
    module = admission_module()
    module.current_gate(packet, initial='--run' in sys.argv)
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    eight.BUDGET = {**eight.BUDGET, 'parent_timeout_seconds': 3300}
    import e2b_offpolicy_parent_v4 as collector
    budget = load('grpo-32k-context-resume-20261011-budget-fork-v1.py')
    collector.context_source = lambda: budget.source_fork()[0]
    original_install = module.install
    module.install = lambda value: original_install(value)
    # Install once and publish the cached baseline core to every immutable phase caller.
    _, learner = install(module, packet)
    module.install = lambda value: (None, learner)
    runtime = module.prepared(packet)
    runtime.main.__globals__['LEARNER'] = HERE/(PREFIX+'learner-v1.py')
    runtime = bind_parent(runtime, packet)
    return load(PREFIX+'counters-v1.py').bind(runtime)


def main():
    if not any(flag in sys.argv[1:] for flag in ('--run', '--collector', '--phase')):
        print('{"default_off":true,"GPU_calls":0,"complete_cycle_qualified":false}')
        return
    require(os.environ.get(OPTIN) == '1' and sys.argv.count('--packet') == 1, 'Explicit root packet required')
    path = Path(sys.argv[sys.argv.index('--packet')+1])
    require(path.is_absolute() and path.stat().st_size <= 2**21, 'Bounded absolute packet required')
    packet = json.loads(path.read_text())
    if '--phase' in sys.argv:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        phase = sys.argv[sys.argv.index('--phase')+1]
        barrier = Path(os.environ['BASELINE32K_GRPO_COUNTER_READY'])
        require(barrier == output.parent/'pm'/(phase+'-ready.json'), 'Exact parent-owned counter barrier required')
        began = time.monotonic()
        while not barrier.exists():
            require(time.monotonic()-began < 35, 'Counter setup barrier expired before framework work')
            time.sleep(.05)
        ready = json.loads(barrier.read_text())
        require(ready == dict(ready=True, parent_pid=os.getppid(), learner_pid=os.getpid(), phase=phase),
            'Counter barrier belongs to another learner/parent')
        _, learner = install(admission_module(), packet)
        learner.prepared().main()
    else:
        prepared(packet).main()


if __name__ == '__main__':
    main()

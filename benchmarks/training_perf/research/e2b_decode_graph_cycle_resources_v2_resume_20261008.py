"""Declared GPU0/phase CPU resource fork; original GRPO math stays unchanged."""
import ast
import copy
import os
from pathlib import Path
import textwrap

from e2b_decode_graph_cycle_admission_resume_20261008 import BASE, require, sha

HERE = Path(__file__).resolve().parent
UUID0 = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
POLICY = {'physical_gpus': [0], 'allocated_CPU_count': 5,
          'actor_offsets': [0, 1], 'learner_offsets': [0, 1],
          'collector_offsets': [2], 'parent_offsets': [3], 'reserved_offsets': [4],
          'actor_threads': 2, 'learner_threads': 2, 'collector_threads': 1,
          'GPU0_added_cap_MiB': 30000, 'process_RAM_GiB': 56, 'Docker_RAM_GiB': 8,
          'actor_closed_before_each_learner': True,
          'learner_capability': [12, 0], 'learner_numerical_qualification_inherited': False}
INSTALLED = False
SEAMS = []


def route(cores):
    cores = sorted(cores)
    require(len(cores) == len(set(cores)) == 5 and all(type(i) is int and i >= 0 for i in cores),
            'Exactly five actual inherited CPU cores required')
    return {'policy': POLICY, 'allocated_cores': cores,
            **{role: [cores[i] for i in POLICY[role + '_offsets']]
               for role in ('actor', 'learner', 'collector', 'parent', 'reserved')}}


def project(packet):
    """Only resource leaves project to old evidence; actual launch never uses it."""
    import json
    base = json.loads(BASE.read_text())
    actual = packet['phase_resource_route']
    require(actual == route(actual['allocated_cores']), 'Actual phase resource policy differs')
    names = ('gpus', 'server_cores', 'learner_cores', 'collector_cores')
    fields = {'gpus': [0], 'server_cores': actual['actor'],
              'learner_cores': actual['learner'], 'collector_cores': actual['collector']}
    marker = {'actual_fields': fields, 'actual_route': actual, 'validation_projection_only': True}
    old = {name: base[name] for name in names}
    require({name: packet[name] for name in names} == fields
            or (packet.get('resource_validation_projection') == marker
                and {name: packet[name] for name in names} == old),
            'Actual or explicitly projected resource fields differ')
    result = copy.deepcopy(packet)
    result.update(old, resource_validation_projection=marker)
    return result


def install():
    global INSTALLED
    if INSTALLED:
        return
    import e2b_decode_graph_cycle_admission_resume_20261008 as graph
    graph.install()
    import e2b_offpolicy_admission_v1 as admission
    import e2b_offpolicy_learner_v1 as learner
    previous = admission.preflight

    def preflight(packet, document):
        return previous(project(packet), document)

    admission.preflight = learner.preflight = preflight
    INSTALLED = True


def extract(raw, name, class_name=None):
    tree = ast.parse(raw)
    nodes = tree.body if class_name is None else next(
        n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent(ast.get_source_segment(raw, node))


def replace(code, before, after, label, count=1):
    require(code.count(before) == count, 'Unique resource seam changed: ' + label)
    SEAMS.append({'label': label, 'before': before, 'after': after, 'count': count})
    return code.replace(before, after)


def function(code, namespace, label):
    scope = namespace
    exec(compile(code, __file__ + ':' + label, 'exec'), scope)
    return scope[next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))]


def collector(original, packet):
    source = HERE / 'e2b_public_episode_worker_v1.py'
    require(sha(source) == '780cd716830fdba9733d986b4e23c6f12e1052f448cfceac02eb7bfaf0217967',
            'Original collector resource source changed')
    raw = source.read_text()
    code = replace(extract(raw, 'admission'), "packet['collector_cores'] == [12, 13]",
                   "packet['collector_cores'] == packet['phase_resource_route']['collector']",
                   'collector admission cores')
    original.admission = function(code, vars(original), 'collector admission')
    code = replace(extract(raw, 'run'), '{12, 13}', "set(packet['phase_resource_route']['collector'])",
                   'collector actual affinity')
    code = replace(code, 'inherited_leases((0, 2))', 'inherited_leases((0,))', 'collector GPU0 lease')
    original.run = function(code, vars(original), 'collector actual resource route')
    return original


def learner():
    install()
    import e2b_offpolicy_learner_v1 as original
    runtime = original.prepared()
    raw = original.SOURCE.read_text()
    code = extract(raw, '_run_admitted')
    code = replace(code, "os.environ['CUDA_VISIBLE_DEVICES'] == GPU2 and set(os.sched_getaffinity(0)) <= {8, 9, 10, 11}",
                   "os.environ['CUDA_VISIBLE_DEVICES'] == _GPU0 and set(os.sched_getaffinity(0)) == set(packet['phase_resource_route']['learner'])",
                   'actual learner GPU0 and two core route')
    code = replace(code, "'Parent must expose physicalGPU2 and four declared learner CPU cores only'",
                   "'Parent must expose physicalGPU0 and the two declared phase learner cores only'", 'learner guard wording')
    code = replace(code, 'inherited_leases((0, 2))', 'inherited_leases((0,))', 'learner GPU0 lease')
    code = replace(code, 'torch.set_num_threads(4)', 'torch.set_num_threads(2)', 'learner two Torch threads')
    code = replace(code, '    torch.cuda.set_device(0)\n',
                   "    torch.cuda.set_device(0)\n    require(list(torch.cuda.get_device_capability(0)) == [12, 0], 'Actual SM120 learner required; no SM89 accuracy inheritance')\n",
                   'learner actual SM120 observation')
    runtime.__dict__['_GPU0'] = UUID0
    runtime._run_admitted = function(code, vars(runtime), 'original learner resource fork')
    # run() resolves this global in the original module; its arithmetic context,
    # forward/backward/Adam/export/fresh restore body is untouched.
    return runtime


def parent(runtime, worker_path, learner_path):
    """Patch only resource sites in the already qualified private lifecycle."""
    from e2b_offpolicy_parent_v1 import lifecycle_source
    import e2b_offpolicy_parent_session_resume_20261008 as session
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    namespace = runtime.main.__globals__
    raw = lifecycle_source()
    for name, changes in (
        ('start_board_energy', [('(0, 2)', '(0,)', 'single board energy', 2)]),
        ('start_actor', [('list(range(8))', "self.packet['server_cores']", 'actor two phase cores', 1),
                         ("head_gate(realized, self.packet['source_sha256'])", "_graph_actual_head_gate(realized, self.packet['source_sha256'])", 'qualified graph actual head', 1)]),
        ('_collect', [('str(PYTHON)', 'str(COLLECTOR_PYTHON)', 'unchanged agent-env collector', 1),
                     ('[12, 13]', "self.packet['collector_cores']", 'collector one phase core', 1)]),
        ('run', [("','.join(UUIDS[i] for i in (0, 2))", "UUIDS[0]", 'parent actual GPU0 only', 1),
                 ('set(range(14)) <= os.sched_getaffinity(0)', "set(self.packet['phase_resource_route']['allocated_cores']) == os.sched_getaffinity(0)", 'parent exact five inherited cores', 1),
                 ("'Queue must own exact UUIDs/CPU0-13'", "'Queue must own GPU0 and exactly five actual allocated cores'", 'parent route wording', 1),
                 ('owner.inherited_leases((0, 2))', 'owner.inherited_leases((0,))', 'parent GPU0 lease', 1),
                 ('os.sched_setaffinity(0, [12, 13])', "os.sched_setaffinity(0, self.packet['phase_resource_route']['parent'])", 'parent one phase core', 1),
                 ('for i in (0, 2)', 'for i in (0,)', 'final GPU0 owner closure', 1)]),
    ):
        code = extract(raw, name, 'Parent')
        for before, after, label, count in changes:
            code = replace(code, before, after, label, count)
        scope = namespace
        if name == 'start_actor':
            scope['_graph_actual_head_gate'] = runtime.Parent.start_actor.__globals__['_graph_actual_head_gate']
        setattr(runtime.Parent, name, function(code, scope, name))
    # Keep the original start-bound session/thread verifier, with only the
    # parent's explicit CPU role changed to the new actual packet role.
    thread = replace(extract(Path(session.__file__).read_text(), 'check_thread'), 'cores = [12, 13]',
                     "cores = parent.packet['phase_resource_route']['parent']", 'actual parent thread core')
    namespace['_resume_check_thread'] = function(thread, dict(vars(session)), 'session thread resource fork')
    gate = ast.parse(extract(raw, 'gate', 'Parent')).body[0]
    loop = next(n for n in gate.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'self.processes')
    gate.body[gate.body.index(loop)] = ast.parse('_resume_bind_roles(self, rows)').body[0]
    thread_try = next(n for n in ast.walk(gate) if isinstance(n, ast.Try))
    thread_try.body = ast.parse('_resume_check_thread(self, pid, rows[pid], int(task.name))').body
    code = ast.unparse(gate)
    code = replace(code, '(0, 2)', '(0,)', 'owner check GPU0 only')
    code = replace(code, '((0, 30000), (2, 22528))', '((0, 30000),)', 'single card cap')
    runtime.Parent.gate = function(code, namespace, 'same session ownership actual resources')
    for name, before, after in (
        ('docker_intent', "'--cpuset-cpus=12,13'", "'--cpuset-cpus=' + _collector_cpuset"),
        ('container_compliant', "== '12,13'", "== _collector_cpuset")):
        code = replace(extract(raw, name), before, after, name + ' actual collector cpuset')
        # The shared private namespace is populated by actual admission before
        # any Docker launch; its quota8GiB/2CPU/256pids remains unchanged.
        exec(compile(code, __file__ + ':' + name, 'exec'), namespace)
    code = replace(extract(raw, '_learner_phase', 'Parent'), 'list(range(8, 12)), 2',
                   "self.packet['learner_cores'], 0", 'learner two cores GPU0 spawn')
    method = function(code, namespace, 'learner phase actual route')
    wrapped = runtime.Parent._learner_phase
    cells = dict(zip(wrapped.__code__.co_freevars, wrapped.__closure__))
    require('original_learner_phase' in cells, 'Actor-close-before-learner wrapper changed')
    cells['original_learner_phase'].cell_contents = method
    spawn = runtime.Parent.spawn

    def phase_spawn(self, command, cores, gpu, label, environment=None):
        route_ = self.packet['phase_resource_route']
        role = 'actor' if label.startswith('actor') else 'collector' if label.startswith('collector') else 'learner'
        require((role != 'learner' or label in ('update', 'restore'))
                and list(cores) == route_[role] and gpu == (None if role == 'collector' else 0),
                'Actual spawned role/CPU/GPU route differs from five-core phase policy')
        threads = '1' if label.startswith('collector') else '2'
        return spawn(self, command, cores, gpu, label, {
            **(environment or {}), 'OMP_NUM_THREADS': threads,
            'MKL_NUM_THREADS': threads, 'OPENBLAS_NUM_THREADS': threads})

    runtime.Parent.spawn = phase_spawn
    code = eight.collector_source()
    code = replace(code, '    install_capture(original, packet, output)\n',
                   '    install_capture(original, packet, output)\n    resource_collector(original, packet)\n',
                   'original collector resource binding')
    # collector_run() compiles collector_source at invocation. Source-bind the
    # existing context/eight-request wrappers and only insert this resource call.
    collector_entry = extract(Path(eight.__file__).read_text(), 'collector_run')
    scope = {**vars(eight), 'collector_source': lambda: code, 'resource_collector': collector}
    before = 'CHAT_CAPTURE_ROUTE=route, install_capture=install_capture)'
    collector_entry = replace(collector_entry, before,
                             'CHAT_CAPTURE_ROUTE=route, install_capture=install_capture, resource_collector=resource_collector)',
                             'private resource helper namespace')
    namespace['_offpolicy_collect'] = function(collector_entry, scope, 'eight-request collector resource route')
    namespace.update(LEARNER=learner_path, __file__=str(worker_path))
    return runtime

"""Tiny source/interface proof of phase resources; no real frameworks/services."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_decode_graph_cycle_resources_v2_resume_20261008 as r
import e2b_decode_graph_cycle_worker_v2_resume_20261008 as worker


def main():
    began = time.monotonic()
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, call):
        try:
            call()
        except (ValueError, KeyError, AssertionError):
            checks.append(name)
        else:
            raise AssertionError(name + ' accepted')

    packet = json.loads((HERE / 'e2b-decode-graph-cycle-resume-20261008-preparation-v1.json').read_text())['packet']
    actual = r.route([21, 22, 23, 24, 25])
    packet.update(phase_resource_route=actual, gpus=[0], server_cores=actual['actor'],
                  learner_cores=actual['learner'], collector_cores=actual['collector'])
    projected = r.project(packet)
    check('exactly4 resource leaves plus typed marker change',
          {k for k in packet.keys() | projected.keys() if packet.get(k) != projected.get(k)}
          == {'gpus', 'server_cores', 'learner_cores', 'collector_cores', 'resource_validation_projection'})
    check('actual packet unmodified', packet['gpus'] == [0] and packet['server_cores'] == [21, 22])
    check('nested projection idempotent', r.project(projected) == projected)
    check('phase reuse is declared and parent/collector disjoint', actual['actor'] == actual['learner']
          and not set(actual['actor']) & set(actual['collector'] + actual['parent'])
          and len(set(sum((actual[k] for k in ('actor', 'collector', 'parent', 'reserved')), []))) == 5)
    for cores in ([0, 1], [0, 1, 2, 3, 3], [0, 1, 2, 3, True], [0, 1, 2, 3, -1]):
        rejects('bad inherited core pool ' + repr(cores), lambda c=cores: r.route(c))
    for key, value in (('gpus', [0, 2]), ('server_cores', [21, 22, 23]),
                       ('learner_cores', [23, 24]), ('collector_cores', [23, 24])):
        bad = copy.deepcopy(packet); bad[key] = value
        rejects('undeclared actual resource ' + key, lambda p=bad: r.project(p))
    bad = copy.deepcopy(projected); bad['resource_validation_projection']['actual_route']['parent'] = [25]
    rejects('forged validation route marker', lambda: r.project(bad))
    runtime = worker.prepared()
    learner = r.learner()
    check('prepared source bindings no frameworks', not any(k in sys.modules for k in ('torch', 'vllm', 'numpy', 'pynvml')))
    check('collector canonical worker routes owned v2', runtime.main.__globals__['__file__'] == str(Path(worker.__file__).resolve()))
    check('parent lease/source scope0 only', (0,) in runtime.Parent.run.__code__.co_consts
          and (0, 2) not in runtime.Parent.run.__code__.co_consts)
    # Every compiled resource function is compared to its original after exact
    # source substitutions. This is not a numerical proof of SM120 execution.
    raw = __import__('e2b_offpolicy_learner_v1').SOURCE.read_text()
    code = r.extract(raw, '_run_admitted')
    seams = [s for s in r.SEAMS if s['label'] in (
        'actual learner GPU0 and two core route', 'learner guard wording', 'learner GPU0 lease',
        'learner two Torch threads', 'learner actual SM120 observation')]
    for seam in seams:
        check('unique learner resource seam ' + seam['label'], code.count(seam['before']) == seam['count'])
        code = code.replace(seam['before'], seam['after'])
    for seam in reversed(seams):
        check('inverse learner resource seam ' + seam['label'], code.count(seam['after']) == seam['count'])
        code = code.replace(seam['after'], seam['before'])
    check('original learner complete arithmetic AST restored', ast.dump(ast.parse(code))
          == ast.dump(ast.parse(r.extract(raw, '_run_admitted'))))
    check('learner still original run and main', learner.run.__code__.co_filename.endswith('e2b_full_cycle_learner_v3.py')
          and learner.main.__code__.co_filename.endswith('e2b_full_cycle_learner_v3.py'))
    cells = dict(zip(runtime.Parent._learner_phase.__code__.co_freevars, runtime.Parent._learner_phase.__closure__))
    check('original actor-closure wrapper remains', 'original_learner_phase' in cells
          and 'Owned actor must close before learner model construction' in runtime.Parent._learner_phase.__code__.co_consts)
    target = cells['original_learner_phase'].cell_contents
    check('private learner phase uses GPU0 route', target.__code__.co_filename.endswith(':learner phase actual route'))
    namespace = runtime.main.__globals__
    old_tree, old_sample, old_stop = namespace['owner'].tree, namespace['owner'].sample, namespace['stop_process']
    with tempfile.TemporaryDirectory() as directory:
        class Parent:
            def __init__(self):
                self.actor = SimpleNamespace(pid=123, returncode=None)
                actor = self.actor
                actor.poll = lambda: actor.returncode
                self.packet = packet
                self.roles = {123: actual['actor']}; self.pid_roles = {(123, 4): actual['actor']}
                self.output = Path(directory); self.runtime_packet = self.output / 'packet.json'
                self.phases = []; self.group = self.output / 'group.json'
            @contextmanager
            def energy_phase(self, _):
                yield
            def gate(self):
                pass
            def spawn(self, command, cores, gpu, label):
                check('actor closed before same-card ' + label, self.actor is None)
                check('actual same-card learner args ' + label, gpu == 0 and cores == actual['learner']
                      and command[1] == str(worker.LEARNER))
                (self.output / label).mkdir()
                (self.output / label / 'learner-result.json').write_text('{"native":true}')
                return label
            def wait(self, process, seconds, label):
                check('unchanged learner120 deadline ' + label, seconds == 120)
        namespace['owner'].tree = lambda _: {123: {'ticks': 4}}
        namespace['owner'].sample = lambda _: {'gpus': {0: {'owners': []}}}
        namespace['stop_process'] = lambda actor, known: setattr(actor, 'returncode', -15)
        try:
            for phase in ('update', 'restore'):
                fake = Parent()
                check('native same-card phase result ' + phase, runtime.Parent._learner_phase(fake, phase) == {'native': True})
                check('actual same-card closure receipt ' + phase, fake.phases[0]['no_model_overlap']
                      and fake.phases[0]['GPU0_owned_actor_absent'])
        finally:
            namespace['owner'].tree, namespace['owner'].sample, namespace['stop_process'] = old_tree, old_sample, old_stop
    # Execute collector resource admission/run using stubbed original callbacks.
    collector = SimpleNamespace(require=r.require, preflight=lambda *_: None, core=lambda: 'original-api',
        Capture=object, collect_attempt=lambda **kw: {'attempt': kw['attempt_index'], 'seed': kw['seed'], 'api': kw['capture_context']},
        Request=object, urlopen=object, json=json, write=lambda *_: None, resident_matches=lambda *_: True,
        os=SimpleNamespace(sched_getaffinity=lambda _: set(actual['collector'])))
    r.collector(collector, packet)
    original = sys.modules.get('e2b_actor_density_v1')
    import types
    lease_calls = []
    sys.modules['e2b_actor_density_v1'] = types.SimpleNamespace(inherited_leases=lambda indices: lease_calls.append(indices))
    try:
        record = collector.run({**packet, 'endpoint': 'http://unused'}, 0, Path('/unused'))
        check('collector original once/actual seed/one GPU lease', record['attempt'] == 0
              and record['seed'] == packet['seeds'][0] and lease_calls == [(0,)])
        collector.os.sched_getaffinity = lambda _: {24}
        rejects('collector actual wrong affinity', lambda: collector.run(packet, 0, Path('/unused')))
    finally:
        if original is None:
            sys.modules.pop('e2b_actor_density_v1', None)
        else:
            sys.modules['e2b_actor_density_v1'] = original
    check('Docker quota/memory/pids unchanged source', all(value in r.extract(
          __import__('e2b_offpolicy_parent_v1').lifecycle_source(), 'container_compliant')
          for value in ('8*2**30', '2*10**9', '256')))
    check('samecard graph runtime byte/source unchanged', r.sha(HERE / 'e2b_decode_graph_cycle_runtime_resume_20261008.py')
          == '43c38f27ab49472ecc64b854cc998ad0ed217c4e7c96de9f26329e01e22817c9')
    default = subprocess.run([sys.executable, str(Path(worker.__file__).resolve())], capture_output=True, text=True, check=True)
    check('actual default off no GPU/services/framework', json.loads(default.stdout) == {
        'status': 'default_off', 'GPU_calls': 0, 'services_started': 0, 'framework_imports': 0})
    result = {'schema': 'e2b_graph_cycle_phase_resource_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
              'check_count': len(checks), 'wall_seconds': time.monotonic() - began,
              'max_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'actual_CPU_affinity': sorted(os.sched_getaffinity(0)), 'framework_imports': 0,
              'GPU_model_service_Docker_calls': 0, 'numeric_SM120_qualification': False,
              'policy': r.POLICY, 'compiled_resource_seams': r.SEAMS,
              'source_sha256': {str(Path(p).resolve()): r.sha(p) for p in
                  (__file__, worker.__file__, r.__file__, HERE / 'e2b_decode_graph_cycle_learner_v2_resume_20261008.py')}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

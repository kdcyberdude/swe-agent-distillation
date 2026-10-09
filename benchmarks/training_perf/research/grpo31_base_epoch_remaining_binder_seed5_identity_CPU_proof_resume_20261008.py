"""Original p.identity launch transition/negative/CLI proof with passive OS metadata."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

import grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_seed5_readout_v7_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    sys.path.insert(0, str(HERE.parents[2] / 'grpo_workstation_lab/orchestration'))
    import qatservicev90_eval_parent_support_v1 as p
    identity_code = p.identity.__code__; unit = 'grpo-lab-passive-original-identity.service'; invocation = 'a' * 32
    allowed = [['/passive/python', '/passive/original-worker.py']]
    class FakeOps(p.Ops):
        def __init__(self, state): self.state = state
        def run(self, command, *, timeout):
            self.state['shows'] += 1
            row = {'ActiveState': self.state.get('active', 'active'), 'InvocationID': self.state.get('invocation', invocation),
                'MainPID': '12345', 'ControlGroup': '/passive/' + unit}
            return SimpleNamespace(returncode=0, stdout='\n'.join(key + '=' + value for key, value in row.items()), stderr='')
        def cmdline(self, pid):
            return allowed[0] if self.state['shows'] > self.state.get('bad_shows', 0) else ['/passive/taskset']
        def start_ticks(self, pid): return 999
    with tempfile.TemporaryDirectory(prefix='grpo31-base-remaining-identity-proof-') as temporary:
        temporary = Path(temporary)
        for label, state in (('immediate', {'shows': 0}), ('exec_transition', {'shows': 0, 'bad_shows': 2})):
            api = SimpleNamespace(Ops=lambda: FakeOps(state), identity=p.identity)
            out = temporary / (label + '.json')
            result = worker.known_launch_identity(api, unit, allowed, invocation=invocation, deadline=time.monotonic() + 1, audit_path=out)
            audit = json.loads(out.read_text())
            check(label + ': actual original identity returns exact unmodified owner', result['main_pid'] == 12345
                and result['main_start_ticks'] == 999 and result['invocation_id'] == invocation and result['cmdline'] == allowed[0]
                and set(result) == {'unit', 'invocation_id', 'main_pid', 'control_group', 'cmdline', 'main_start_ticks'})
            check(label + ': exact original capture receipt', audit['owner'] == result and audit['signals'] == 0
                and audit['identity_ambiguity_count'] == int(label == 'exec_transition'))
        for label, state, seconds in (
            ('foreign_invocation', {'shows': 0, 'invocation': 'b' * 32}, 1),
            ('terminal_launch', {'shows': 0, 'active': 'inactive'}, 1),
            ('unrelated_argv_deadline', {'shows': 0, 'bad_shows': 1000}, .12),
        ):
            out = temporary / (label + '.json'); api = SimpleNamespace(Ops=lambda: FakeOps(state), identity=p.identity)
            try: worker.known_launch_identity(api, unit, allowed, invocation=invocation, deadline=time.monotonic() + seconds, audit_path=out)
            except RuntimeError as error:
                audit = json.loads(out.read_text())
                check(label + ': original ambiguity retained without owner admission', str(error) == 'QAT unit identity ambiguous: ' + unit
                    and audit['owner'] is None and audit['first_original_ambiguity']['message'] == str(error)
                    and audit['failure']['message'] == str(error) and audit['signals'] == 0)
            else: raise AssertionError('Foreign/terminal/unrelated owner admitted')
        old_prepared, old_argv = worker.prepared, sys.argv; calls = []
        try:
            worker.prepared = lambda index: {'execute': lambda output, plan: calls.append(('run', index, str(output), str(plan))),
                'service': SimpleNamespace(request=lambda manifest, output, *, capacity: calls.append(('capacity', index, capacity)))}
            plan = temporary / 'passive-plan.json'; plan.write_text('{"bounded_attempt_index":5}')
            sys.argv = [worker.__file__, '--run', '--plan', str(plan), '--output', str(temporary / 'passive-output')]; worker.main()
            check('actual original argparse run routes seed5 execute', calls[0][0:2] == ('run', 5))
            sys.argv = [worker.__file__, '--capacity', '--manifest', str(temporary / 'passive-manifest.json'), '--output', str(temporary / 'passive-capacity')]; worker.main()
            check('actual original argparse capacity routes original prepared2 request', calls[1] == ('capacity', 2, True))
        finally: worker.prepared, sys.argv = old_prepared, old_argv
    tree, seams, routes = worker.tree(); inverse = copy.deepcopy(tree); reverse = {value: key for key, value in routes.items()}
    for node in ast.walk(inverse):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse: node.value = reverse[node.value]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'known_launch_identity':
            node.func = ast.parse('p.identity', mode='eval').body; node.args[0] = ast.parse('p.Ops()', mode='eval').body
            node.keywords = [keyword for keyword in node.keywords if keyword.arg not in ('deadline', 'audit_path')]
    check('entire original worker inverse exact except3 explicit seams', set(seams.values()) == {1}
        and ast.dump(inverse, include_attributes=False) == ast.dump(worker.prior.tree(5)[0], include_attributes=False))
    runtime = worker.prepared(5)
    for label, namespace in (('worker', runtime), ('service', vars(runtime['service'])), ('authority', vars(runtime['d']))):
        check('all actual/nested ' + label + ' globals resolve', not worker.prior.unresolved_globals(namespace)['missing'])
    old_reader = reader.prior.prepared(5); new_reader = reader.prepared(5)
    for name in ('assess', 'assess_export', 'admission', 'episode_affinity_gate', 'numeric_episode_gate', 'service_affinity_gate'):
        check('original reader ' + name + ' code unchanged', new_reader[name].__code__ is old_reader[name].__code__ or
            (new_reader[name].__code__.co_code == old_reader[name].__code__.co_code and new_reader[name].__code__.co_consts == old_reader[name].__code__.co_consts))
    check('original p.identity function untouched', p.identity.__code__ is identity_code)
    check('no framework imported', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')))
    result = {'schema': 'grpo31_seed5_known_returned_identity_CPU_proof_v1', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'scope': 'Original p.identity with passive external process/unit metadata; actual argparse routes and original source inverse. No service/GPU/HTTP/framework/rollout launch.',
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()},
        'reader': {'path': str(Path(reader.__file__).resolve()), 'sha256': hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest()},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}, 'GPU_HTTP_framework_service_calls': 0}
    output = HERE / 'grpo31-base-remaining-seed5-known-identity-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()

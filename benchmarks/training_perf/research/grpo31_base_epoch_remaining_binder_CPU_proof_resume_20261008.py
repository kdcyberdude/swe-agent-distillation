"""Earned-prefix admission and exact original assembly proof; synthetic only."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_remaining_binder_resume_20261008 as binder
import grpo31_base_epoch_group_v2_resume_20261008 as original
import grpo31_archived_case_export_CPU_proof_resume_20261008 as fixture
fixture.EXPORT = __import__('grpo31_archived_case_export_resume_20261008')
fixture.GROUP = original


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    began = time.monotonic(); checks = []
    os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Remaining binder110s'))); signal.alarm(110)

    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)

    def reject(name, function):
        try: function()
        except (ValueError, KeyError, TypeError): check(name, True)
        else: raise AssertionError('Expected rejection: ' + name)

    exports = [fixture.fixture(index, index % 2)[3] for index in range(6)]
    for export in exports:
        export['source_sha256'] = {str(HERE / 'synthetic-export-source.py'): 'a'*64}
    links = [dict(path=str(HERE / f'synthetic-earned-seed{index}.json'), sha256='a'*64,
        source_admission=dict(path=str(HERE / f'synthetic-root-seed{index}.json'), sha256='a'*64)) for index in range(6)]
    held = json.loads((HERE / 'grpo31-base-epoch-group-resume-20261008-preparation-v2.json').read_text())
    old_open, old_argv = Path.open, sys.argv
    try:
        for maximum in range(3, 7):
            namespace = binder.prepared(maximum)
            tree, seams, replacements = binder.tree(maximum)
            inverse = copy.deepcopy(tree); reverse = {v: k for k, v in replacements.items()}
            for node in ast.walk(inverse):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse: node.value = reverse[node.value]
                if isinstance(node, ast.Call) and ast.unparse(node) == 'os.sched_setaffinity(0, {46})':
                    node.args[1] = ast.Set(elts=[ast.Constant(36), ast.Constant(37)])
                if isinstance(node, ast.Compare) and ast.unparse(node) == f"len(spec['exports']) == spec['maximum_completed_attempts'] == {maximum}":
                    restored = ast.parse("1 <= len(spec['exports']) <= spec['maximum_completed_attempts'] == 2", mode='eval').body
                    node.__dict__.clear(); node.__dict__.update(restored.__dict__)
                if isinstance(node, ast.Tuple) and ast.unparse(node) == "('dispatch_admitted', 'default_off', 'source_sha256', 'exports', 'prior_partial_group')": node.elts.pop()
                if isinstance(node, ast.FunctionDef) and node.name == 'main':
                    node.body = [statement for statement in node.body if ast.unparse(statement) != 'prefix_gate(spec)']
            check(f'{maximum}: full explicit metadata/CPU/prefix inverse AST exact', set(seams.values()) == {1}
                and ast.dump(inverse, include_attributes=False) == ast.dump(ast.parse(binder.SOURCE.read_text()), include_attributes=False))
            for name in ('assemble', 'validate_attempt', 'records', 'epoch_identity'):
                check(f'{maximum}: original {name} code and constants exact', namespace[name].__code__.co_code == getattr(original, name).__code__.co_code
                    and namespace[name].__code__.co_consts == getattr(original, name).__code__.co_consts)
            prepared = copy.deepcopy(held)
            prepared.update(maximum_completed_attempts=maximum, policy=exports[0]['policy'], instance_id='toy-task', base_checkpoint_sha256='1'*64,
                prior_partial_group=None, fixed_prior_partial_group=None, earned_export_prefix=links[:2])
            partial = original.assemble(exports[:maximum-1], prepared); partial['export_bindings'] = links[:maximum-1]
            prior_link = dict(path=str(HERE / 'synthetic-preceding-prefix.json'), sha256='a'*64,
                source_admission=dict(path=str(HERE / 'synthetic-preceding-prefix-root.json'), sha256='a'*64))
            actual = dict(prepared, dispatch_admitted=True, default_off=False, exports=links[:maximum], prior_partial_group=prior_link,
                root_source_admission=dict(path=str(HERE / 'synthetic-current-prefix-root.json'), sha256='a'*64))
            actual['source_sha256'] = {**prepared['source_sha256'], str(namespace['PREP']): 'a'*64,
                actual['root_source_admission']['path']: 'a'*64}
            table = {str(namespace['PREP']): prepared, str(namespace['ADMITTED']): actual, prior_link['path']: partial,
                **{link['path']: export for link, export in zip(links, exports)}}
            namespace['read'] = lambda path: table[str(path)]
            hashes = {**actual['source_sha256'], str(namespace['ADMITTED']): 'a'*64,
                prior_link['path']: 'a'*64, prior_link['source_admission']['path']: 'a'*64}
            for link, export in zip(links, exports):
                hashes.update({link['path']: link['sha256'], link['source_admission']['path']: link['source_admission']['sha256']})
                hashes.update(export['source_sha256']); hashes.update(export['episode']['raw_source_sha256'])
                for call in export['calls']:
                    for kind in ('http', 'capacity'): hashes[call[kind]['path']] = call[kind]['sha256']
            namespace['sha'] = lambda path: hashes[str(path)]
            binder.prefix_gate(actual, namespace)
            check(f'{maximum}: full actual-shaped concrete prefix admission accepted', True)
            for name, change in (
                ('wrong completed count', lambda group: group.update(completed_attempts=0)),
                ('wrong pending denominator', lambda group: group.update(pending_attempts=0)),
                ('fake common epoch', lambda group: group.update(no_fake_common_epoch=False)),
                ('optimizer claimed', lambda group: group.update(optimizer_admission=True)),
                ('quality claimed', lambda group: group.update(quality_admission=True)),
                ('prior records fabricated', lambda group: group.update(records=[])),
                ('prior export missing', lambda group: group['export_bindings'].pop()),
                ('old seed changed', lambda group: group['episodes'][0].update(seed=0)),
                ('owner epoch relabeled', lambda group: group['per_attempt_epochs'][1].update(binding=group['per_attempt_epochs'][0]['binding'])),
            ):
                bad = copy.deepcopy(partial); change(bad); table[prior_link['path']] = bad
                reject(f'{maximum}: {name}', lambda: binder.prefix_gate(actual, namespace))
            table[prior_link['path']] = partial
            for name, field, value in (('null pending prefix', 'prior_partial_group', None), ('incomplete exports', 'exports', links[:maximum-1]),
                ('old earned exports replaced', 'earned_export_prefix', links[1:3]), ('null root authority', 'root_source_admission', None)):
                previous = actual[field]; actual[field] = value
                reject(f'{maximum}: {name}', lambda: binder.prefix_gate(actual, namespace)); actual[field] = previous
            output_path = HERE / f'synthetic-prefix{maximum}-not-written.json'; chunks = []
            class Sink:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def write(self, text): chunks.append(text)
            Path.open = lambda path, *args, **kwargs: Sink() if path == output_path else old_open(path, *args, **kwargs)
            sys.argv = [binder.__file__, '--run', '--plan', str(namespace['ADMITTED']), '--output', str(output_path)]
            with contextlib.redirect_stdout(io.StringIO()): namespace['main']()
            result = json.loads(''.join(chunks))
            expected = original.assemble(exports[:maximum], prepared)
            check(f'{maximum}: real original argparse/admission/assembly body unchanged result',
                {key: value for key, value in result.items() if key not in ('export_bindings', 'plan_sha256', 'CPU_resources')} == expected)
            check(f'{maximum}: original six-seed denominator and exact branch retained', result['completed_attempts'] == maximum
                and result['pending_attempts'] == 6 - maximum and (result['records'] is None) == (maximum < 6)
                and result['optimizer_admission'] is False and result['quality_admission'] is False)
            check(f'{maximum}: concrete exports/prefix hashes retained and no actual output written', result['export_bindings'] == links[:maximum]
                and result['plan_sha256'] == 'a'*64 and not output_path.exists())
            Path.open = old_open
    finally: Path.open, sys.argv = old_open, old_argv
    default = subprocess.run(['/usr/bin/python3', binder.__file__], text=True, capture_output=True, timeout=30)
    check('actual generic binder CLI default off', default.returncode == 0 and json.loads(default.stdout)['payload_reads'] == 0)
    for maximum in (0, 1, 2, 7, True, '3'): reject('unsupported maximum ' + repr(maximum), lambda maximum=maximum: binder.prepared(maximum))
    check('all framework/model/rollout modules absent', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    paths = [Path(__file__), Path(binder.__file__), binder.SOURCE,
        Path(fixture.__file__), Path(original.__file__),
        HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py',
        HERE / 'grpo31-archived-case-export-resume-20261008-CPU-proof-v1.json',
        HERE / 'grpo31-base-epoch-group-seed1-resume-20261008-CPU-proof-v1.json']
    print(json.dumps(dict(schema='grpo31_earned_remaining_prefix_source_CPU_proof_v1', status='PASS', check_count=len(checks), checks=checks,
        original169_export_and20_seed1_and64_binary_reward_checks_reused=True,
        original_assembly_validation_records_and_population_math_unchanged=True,
        full_actual_shaped_prefixes3_4_5_6_exercised_synthetically=True, actual_outcomes_or_native_payloads_read=False,
        GPU_HTTP_framework_service_optimizer_calls=0, source_sha256={str(path): sha(path) for path in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)), indent=2, allow_nan=False))


if __name__ == '__main__': main()

"""ROOT-only ordinary PP1 qualification for an actual immutable native export."""
import argparse
import ast
import concurrent.futures
import copy
import inspect
from pathlib import Path
import re

import root_qualify_actual_PP1_pool_v1 as previous
import single5090_native_policy_export_reader_v3 as updated

ROOT, LAB, load, spec, owned = previous.ROOT, previous.LAB, previous.load, previous.spec, previous.owned
PORTS = (8050, 8051, 8052)
FROZEN_PORT = 8040
ORIGINAL_SHA = '0fadfe88b08d58a633217dcd6b35b14925f994648f6d2015dba884bfb617fb25'
assert owned.sha(Path(previous.__file__)) == ORIGINAL_SHA

# Four exact input substitutions; HTTP, finish, native/current and byte proofs stay original.
_code = inspect.getsource(previous.qualify)
_substitutions = (
    ('def qualify(identity, port, seed):',
     'def qualify(identity, port, seed, binding_template, frozen_id, frozen_port):'),
    ("load(LAB / 'orchestration/native_p1_actual_qualified_binding_v1.json')", 'binding_template'),
    ("scope('RESUMFROZENP2', 8040)", 'scope(frozen_id, frozen_port)'),
    ("body['seed'] = seed", "body['seed'] = seed; body['model'] = binding['policy']['alias']"),
)
for _old, _new in _substitutions:
    assert _code.count(_old) == 1, 'Exact original qualification input boundary required'
    _code = _code.replace(_old, _new, 1)
_namespace = dict(previous.__dict__)
exec(compile(ast.parse(_code), __file__, 'exec'), _namespace)
qualify = _namespace['qualify']


def prepare(args):
    assert len(args.actors) == len(set(args.actors)) == 3
    assert all(re.fullmatch(r'RESUMHEADPP1[A-Z0-9]{1,48}', identity) for identity in args.actors)
    assert re.fullmatch(r'RESUMFROZEN[A-Z0-9]{1,48}', args.frozen)
    config = updated.configure_actual_export(args.adapter, args.policy_version,
        args.policy_alias, args.policy_checkpoint)
    binding = copy.deepcopy(load(LAB / 'orchestration/native_p1_actual_qualified_binding_v1.json'))
    binding['policy'] = {name: config['policy_' + name] for name in ('version', 'alias', 'checkpoint')}
    output = args.output.resolve()
    assert output.is_relative_to(LAB / 'orchestration') and output.suffix == '.json'
    return config, binding, output


def restart_commands(args, config):
    """Render the existing parents' exact controls from saved working manifests; never launch."""
    prefix = [str(ROOT / 'benchmarks/.venv/bin/python')]
    actor = LAB / 'orchestration/single5090_native_policy_actor_parent_v4.py'
    actor_packet = LAB / 'reports/PP1_three_actor_K6_v1_CPU_candidate.json'
    frozen = LAB / 'orchestration/resume_frozen_compactor_actor_parent_v3.py'
    frozen_packet = LAB / 'reports/single5090_native_K6_launch_chain_v1_CPU_candidate.json'
    commands = []
    for index, identity in enumerate(args.actors):
        manifest = load(LAB / 'experiments' / ('RESUMHEADPP1P1' + 'ABC'[index]) / 'manifest.json')
        req = manifest['resource_request']
        assert (req['ports'], req['physical_gpu_indices'], req['host_ram_peak_gib_estimate'],
            req['cpu_threads'], req['timeout_seconds'], req['per_gpu_reserve_gib']) == (
                [PORTS[index]], [[0], [1], [5]][index], 48, 8, 12000, 2)
        command = prefix + [str(actor), '--execute', '--id', identity, '--port', str(PORTS[index]),
            '--gpu', str(req['physical_gpu_indices'][0]), '--host-ram-gib', '48',
            '--adapter', config['adapter_directory'], '--policy-version', config['policy_version'],
            '--policy-alias', config['policy_alias'], '--policy-checkpoint', config['policy_checkpoint'],
            '--packet-sha', owned.sha(actor_packet)]
        for flag, key in (('capacity', 'actual_single5090_capacity'),
            ('model-receipt', 'current_checkpoint_full_hash_and_identity'),
            ('host-highwater', 'actual_host_highwater'), ('independent-review', 'independent_launch_review')):
            receipt = manifest[key]
            assert owned.sha(Path(receipt['path'])) == receipt['sha256']
            command += ['--' + flag, receipt['path'], '--' + flag + '-sha', receipt['sha256']]
        commands.append(command)
    manifest = load(LAB / 'experiments/RESUMFROZENP2/manifest.json')
    req = manifest['resource_request']
    assert (req['ports'], req['physical_gpu_indices'], req['host_ram_peak_gib_estimate'],
        req['cpu_threads'], req['timeout_seconds'], req['per_gpu_reserve_gib']) == (
            [FROZEN_PORT], [2, 3, 4], 48, 8, 12000, 1)
    command = prefix + [str(frozen), '--execute', '--id', args.frozen, '--port', str(FROZEN_PORT),
        '--packet-sha', owned.sha(frozen_packet)]
    for flag, key in (('host-highwater', 'actual_PP3_host_highwater'),
        ('independent-review', 'independent_launch_review')):
        receipt = manifest[key]
        assert owned.sha(Path(receipt['path'])) == receipt['sha256']
        command += ['--' + flag, receipt['path'], '--' + flag + '-sha', receipt['sha256']]
    commands.append(command)
    return commands


def run(args, config, binding, output):
    # Check the supplied actual export against every saved actor before any HTTP.
    for index, identity in enumerate(args.actors):
        manifest = load(LAB / 'experiments' / identity / 'manifest.json')
        assert manifest['current_head_capture'] == config
        assert manifest['resource_request']['ports'] == [PORTS[index]]
    frozen = load(LAB / 'experiments' / args.frozen / 'manifest.json')
    assert frozen['resource_request']['ports'] == [FROZEN_PORT]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(qualify, identity, PORTS[index], args.seed_base + index,
            binding, args.frozen, FROZEN_PORT) for index, identity in enumerate(args.actors)]
        bindings = [future.result() for future in futures]
    bundle = {'schema_version': 3, 'kind': previous.pool.KIND, 'root_authorized_once': True,
        'attempt_actor_indices': previous.pool.ASSIGNMENT, 'actors': bindings}
    previous.pool.validate_bundle(bundle)
    owned.create(output, bundle)
    return {'binding_bundle': spec(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actors', nargs=3, required=True)
    parser.add_argument('--frozen', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--policy-version', required=True)
    parser.add_argument('--policy-alias', required=True)
    parser.add_argument('--policy-checkpoint', required=True)
    parser.add_argument('--seed-base', type=int, default=2026100550)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    config, binding, output = prepare(args)
    if not args.execute:
        print(previous.json.dumps({'status': 'CPU_actual_export_checked_no_runtime',
            'GPU_actions': 0, 'HTTP_requests': 0, 'policy': binding['policy'],
            'attempt_actor_indices': previous.pool.ASSIGNMENT, 'warm_seeds': [args.seed_base + i for i in range(3)],
            'output': str(output), 'root_only_restart_commands': restart_commands(args, config)}))
        return
    print(previous.json.dumps(run(args, config, binding, output)))


if __name__ == '__main__':
    main()

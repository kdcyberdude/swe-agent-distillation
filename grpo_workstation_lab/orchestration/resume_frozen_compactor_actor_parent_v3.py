"""Same current-boot PP3 frozen compactor; measured explicit 48GiB host cap."""
from datetime import datetime
from types import FunctionType

import resume_frozen_compactor_actor_parent_v2 as _frozen_source_v3
for name, value in _frozen_source_v3.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _frozen_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen_source_v3.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import single5090_native_K6_launch_chain_gate_v1 as gate

HIGHWATER_PATH = LAB / 'experiments/RESUMFROZENBOOT3/root_actual_preterminal_host_memory_v1.json'
HIGHWATER_SPEC = None
_configure48, _build48 = configure_namespace, build
_ordinary_worker48 = None


def configure_namespace(identity, port, highwater=None):
    global HIGHWATER_SPEC, _ordinary_worker48, worker
    _configure48(identity, port)
    _ordinary_worker48 = worker
    worker = _checked_worker48
    HIGHWATER_SPEC = highwater


def host_highwater_gate(spec, new_argv):
    assert Path(spec['path']).resolve() == HIGHWATER_PATH
    row = gate.proof.checked(spec)
    artifact = HIGHWATER_PATH.parent
    original = load(artifact / 'manifest.json'); owner = load(artifact / 'parent_owned_v1.json')
    assert row['scope'] == 'Measured actual PP3 serving or collector owner only; no PP1 capacity claim'
    assert row['owner'] == owner and owner['unit'] == original['unit']
    current = row['current_unit']
    assert current['ActiveState'] == 'active' and int(current['MainPID']) == owner['main_pid']
    assert current['InvocationID'] == owner['invocation_id'] and current['ControlGroup'] == owner['control_group']
    props = dict(line.split('=', 1) for line in row['MemoryCurrent_MemoryPeak_original_output'].splitlines())
    peak = int(props['MemoryPeak'])
    assert 0 < peak <= 40 * 2**30, '48GiB requires actual PP3 peak plus8GiB margin'
    boot_seconds = int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    assert datetime.fromisoformat(row['UTC']).timestamp() >= boot_seconds
    req = original['resource_request']
    assert req['physical_gpu_indices'] == [2, 3, 4] and req['host_ram_peak_gib_estimate'] == 64
    assert original['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1' and original['frozen_policy'] is True
    assert original['current_head_capture_enabled'] is False and 'current_head_capture' not in original
    for path in (Path(_frozen_source_v3.__file__), gate.MODEL_RECEIPT):
        assert original['source_sha256'].get(str(path.relative_to(ROOT))) == sha(path)
    old_argv, next_argv = list(original['actor_argv']), list(new_argv)
    old_argv[old_argv.index('--port') + 1] = next_argv[next_argv.index('--port') + 1]
    assert old_argv == next_argv and '--lora-modules' not in next_argv, 'Only namespace and explicit host cap may change'
    assert load(artifact / 'server_config.json')['argv'] == original['actor_argv']
    return row


def build():
    gate.current_model()
    assert HIGHWATER_SPEC is not None, 'Explicit actual original PP3 highwater receipt required'
    manifest = _build48()
    host_highwater_gate(HIGHWATER_SPEC, manifest['actor_argv'])
    req = manifest['resource_request']
    assert req['host_ram_peak_gib_estimate'] == 64 and req['host_ram_reserve_gib'] == 0
    req['host_ram_peak_gib_estimate'] = 48
    manifest.update(actual_PP3_host_highwater=HIGHWATER_SPEC, host_cap_changed_only=True,
        previous_host_cap_gib=64, actual_peak_plus_margin_required_gib=48, PP1_capacity_claim=False)
    for path in (Path(__file__), Path(_frozen_source_v3.__file__), HIGHWATER_PATH,
        HIGHWATER_PATH.parent / 'manifest.json', HIGHWATER_PATH.parent / 'parent_owned_v1.json',
        HIGHWATER_PATH.parent / 'server_config.json'):
        manifest['source_sha256'][str(path.relative_to(ROOT))] = sha(path)
    manifest['source_sha256'].update(gate.source_pins())
    return manifest


def _checked_worker48(path):
    manifest = load(path)
    configure_namespace(manifest['id'], manifest['resource_request']['ports'][0], manifest['actual_PP3_host_highwater'])
    gate.launch_review(manifest['independent_launch_review'])
    rebuilt = build()
    assert all(manifest[key] == value for key, value in rebuilt.items() if key != 'source_sha256')
    assert all(manifest['source_sha256'].get(p) == h for p, h in gate.pinned(manifest['independent_launch_review']).items())
    return _ordinary_worker48(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest', type=Path); parser.add_argument('--id'); parser.add_argument('--port', type=int)
    parser.add_argument('--packet-sha')
    for name in ('host-highwater', 'independent-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    if args.worker:
        assert args.manifest is not None and not args.execute
        _checked_worker48(args.manifest); return
    if args.id is None and not args.execute:
        print(json.dumps({'status': 'CPU_dry_frozen48_requires_actual_PP3_peak_and_review', 'GPU_actions': 0,
            'HTTP_requests': 0, 'host_memory_gib': 48, 'PP1_capacity_claim': False})); return
    highwater = {'path': str(args.host_highwater.resolve()), 'sha256': args.host_highwater_sha}
    configure_namespace(args.id, args.port, highwater)
    manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_actual_PP3_peak_dry_no_actions', 'manifest': manifest})); return
    packet = gate.proof.checked({'path': str(gate.PACKET), 'sha256': args.packet_sha})
    assert packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
    review = {'path': str(args.independent_review.resolve()), 'sha256': args.independent_review_sha}
    gate.launch_review(review)
    manifest['independent_launch_review'] = review
    manifest['source_sha256'].update(packet['source_sha256'])
    manifest['source_sha256'].update(gate.pinned(review))
    manifest['source_sha256'][str(gate.PACKET.relative_to(ROOT))] = sha(gate.PACKET)
    resources = parent.resource_preflight([manifest])
    assert not TMP.exists() and not TMP.is_symlink()
    allowed = [manifest['command'][2:], manifest['actor_argv'], [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = parent.launch(manifest, manifest['source_sha256'], resources, allowed=allowed)
    print(json.dumps({'launched': IDENT, 'original_owner': owner, 'resources': resources}), flush=True)


if __name__ == '__main__': main()

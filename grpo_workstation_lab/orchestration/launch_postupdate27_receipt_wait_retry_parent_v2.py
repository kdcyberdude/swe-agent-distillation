"""Root-only fresh neutral probes; both existing actor27 invocations stay live."""
import argparse
import copy
import json
from pathlib import Path
import launch_postupdate27_parallel_parent_v1 as old

R, G, p, parent = old.R, old.G, old.p, old.parent
PACKET = G / 'reports/postupdate27_receipt_wait_focused_CPU_candidate_v2.json'
OLD_PACKET_SHA = 'f901cf2cae2a7fbe6f03e94bbe55c4f3bb3482081b08871510cb0b24c945dfba'
TARGETS = (
    ('POSTUPDATESYNCPROBE27RECEIPTWAITV4', 'postupdate27_sync_probe_receipt_wait_v4.py'),
    ('POSTUPDATESYNCPROBE27_4090RECEIPTWAITV3', 'postupdate27_4090_sync_probe_receipt_wait_v3.py'),
)


def build(packet_sha=None):
    entries, pins = old.sources_and_entries()
    previous = parent.checked(old.CPU_PACKET, OLD_PACKET_SHA)
    parent.verify_pins(previous['source_sha256'])
    pins.update(previous['source_sha256'])
    pins[str(old.CPU_PACKET.relative_to(R))] = OLD_PACKET_SHA
    candidate = parent.checked(PACKET, packet_sha) if packet_sha else old.load(PACKET)
    parent.require(candidate['CPU_checks_status'] == 'pass' and candidate['CUDA_initialized'] is False
        and candidate['original_controller_CPU_packet_sha256'] == OLD_PACKET_SHA,
        'Exact focused CPU and frozen original controller required')
    parent.verify_pins(candidate['new_source_sha256'])
    pins.update(candidate['new_source_sha256'])
    pins[str(PACKET.relative_to(R))] = p.sha(PACKET)
    manifests = old.manifests_for('sync', entries, pins)
    for manifest, (ident, source) in zip(manifests, TARGETS):
        output = G / 'experiments' / ident
        manifest.update(id=ident, unit='grpo-lab-' + ident.lower() + '.service',
            command=[str(R/'benchmarks/.venv/bin/python'), str(G/'adapters'/source),
                     '--manifest', str(output/'manifest.json')])
        manifest['resource_request']['artifact_root'] = str(output)
    return entries, pins, manifests



def merge_probe_template(manifest, probe):
    # Old templates may carry an old unit even when lease ID/argv are fresh.
    fresh = {key: manifest[key] for key in ('id', 'unit', 'command', 'resource_request')}
    manifest.update(probe)
    manifest.update(fresh)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    parent.require(not args.execute or bool(args.packet_sha), 'Execute needs exact focused packet hash')
    entries, pins, manifests = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'status': 'CPU_default_dry_no_actions', 'source_count': len(pins),
            'manifests': [{key:value for key,value in m.items() if key!='source_sha256'} for m in manifests],
            'existing_actors_restart': False, 'optimizer_admission': False})); return
    export, actual = old.actual_export_gate(entries); pins.update(actual)
    resources = old.resource_preflight(manifests)
    owners = []
    try:
        for (_, candidate, template), manifest in zip(entries, manifests):
            actor_owner, selected = old.selected_snapshot(candidate)
            probe = copy.deepcopy(template['sync_probe_manifest_template'])
            probe.update(root_authorized_once=True, original_service_owner=actor_owner,
                workers=selected['workers'],
                server_config_sha256=p.sha(G/'experiments'/candidate['actor']['id']/'server_config.json'),
                adapter_tensor_sha256=export['adapter_tensor_sha256'], source_sha256=pins)
            merge_probe_template(manifest, probe)
            output = Path(manifest['resource_request']['artifact_root'])
            owner = old.launch(manifest, pins, resources)
            owners.append((owner, output))
    except BaseException:
        for owner, output in reversed(owners):
            parent.cleanup(owner, output)
        raise
    print(json.dumps({'launched_once': True, 'owners': [o for o,_ in owners],
        'resources': resources, 'existing_actors_restart': False,
        'canonical_matched_policy_qualified': False, 'optimizer_admission': False}), flush=True)


if __name__ == '__main__':
    main()

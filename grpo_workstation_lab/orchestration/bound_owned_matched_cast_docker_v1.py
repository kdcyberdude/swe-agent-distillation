"""Enforce zero additional swap only for the current root-owned recovery containers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p

def main(owner_path, output):
    owner = json.loads(owner_path.read_text())
    assert owner_path == G / 'experiments/REAL5K6MATCHEDCASTV1/parent_owned_v1.json'
    group = owner_path.parent / 'group'
    seen = set()
    deadline = time.monotonic() + 6120
    ops = p.Ops()
    while time.monotonic() < deadline:
        alive = ops.start_ticks(owner['main_pid']) == owner['main_start_ticks']
        if alive:
            p.identity(ops, owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
        ids = subprocess.check_output(['docker', 'ps', '-q', '--no-trunc'], text=True, timeout=8).split()
        owned = []
        for ident in ids:
            row = json.loads(subprocess.check_output(['docker', 'inspect', ident], text=True, timeout=8))[0]
            binds = [mount for mount in row['Mounts'] if mount['Type'] == 'bind'
                and group in Path(mount['Source']).resolve().parents
                and Path(mount['Source']).name == 'workspace']
            if not binds:
                continue
            assert len(binds) == 1 and row['Id'] == ident
            assert row['HostConfig']['Memory'] == 8*1024**3 and row['HostConfig']['NanoCpus'] == 2*10**9
            owned.append(ident)
            if ident not in seen:
                if row['HostConfig']['MemorySwap'] != 8*1024**3:
                    subprocess.run(['docker', 'update', '--memory-swap', str(8*1024**3), ident],
                        check=True, capture_output=True, text=True, timeout=8)
                after = json.loads(subprocess.check_output(['docker', 'inspect', ident], text=True, timeout=8))[0]
                assert after['HostConfig']['MemorySwap'] == after['HostConfig']['Memory'] == 8*1024**3
                p.create(output / f'owned_container_{ident}.json', {'utc': datetime.now(timezone.utc).isoformat(),
                    'original_collector_owner': owner, 'container_id': ident, 'workspace_bind': binds[0],
                    'Memory_bytes': after['HostConfig']['Memory'], 'MemorySwap_bytes': after['HostConfig']['MemorySwap'],
                    'NanoCpus': after['HostConfig']['NanoCpus'], 'external_additional_swap_bytes': 0})
                seen.add(ident)
                print(json.dumps({'owned_container_bounded': ident, 'additional_swap_bytes': 0}), flush=True)
        if len(owned) > 1:
            print(json.dumps({'observed_owned_container_overlap':len(owned),'container_ids':owned}),flush=True)
        if not alive:
            assert not owned, 'terminal collector retains an owned Docker container'
            break
        time.sleep(12)
    print(json.dumps({'watch_complete': True, 'exact_owned_containers': len(seen)}), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.owner_path.resolve(), args.output.resolve())

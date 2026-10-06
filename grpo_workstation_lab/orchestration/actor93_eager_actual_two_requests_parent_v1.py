"""Record two genuine neutral requests from the owned fresh eager actor."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import urllib.request

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import actor93_eager_diagnostic_launcher_v1 as actor
import actor93_eager_diagnostic_witness_v1 as witness
import qatservicev90_eval_parent_support_v1 as p


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    O = actor.ARTIFACT
    owner_path = O / 'parent_owned_v1.json'
    owner = json.loads(owner_path.read_text())
    m = json.loads((O / 'manifest.json').read_text())
    w = witness.ServiceWitness(unit=actor.UNIT, config_path=O / 'server_config.json',
        base_url='http://127.0.0.1:8023/v1', expected_gpu_uuids=m['resource_request']['gpu_uuids'])
    config = O / 'head_row_observer/config.json'
    armed = False
    for name, filename in [('first183', 'actual_actor_fresh93_decode183_request_v1.json'),
                           ('late8', 'actual_actor_fresh93_segment13_decode8_request_v1.json')]:
        current = p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
        assert all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
        live = w()
        before = {'observed_live': live, 'selected': w.selected}
        p.create(O / f'parent_{name}_selected_before_v1.json', before)
        if not armed:
            p.create(O / 'head_row_observer/arm.json', {
                'root_authorized_once': True, 'observer_config_sha256': p.sha(config),
                'parent_owned': {'path': str(owner_path), 'sha256': p.sha(owner_path)},
                'invocation_id': owner['invocation_id']})
            armed = True
        request_path = G / 'reports' / filename
        request_bytes = request_path.read_bytes()
        request = json.loads(request_bytes)
        assert request['max_tokens'] == (183 if name == 'first183' else 8)
        url = 'http://127.0.0.1:8023/v1/chat/completions'
        start = now()
        req = urllib.request.Request(url, data=request_bytes,
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=360) as response:
            status, headers, raw = response.status, dict(response.headers), response.read()
        raw_path = O / f'parent_direct_{name}_response_v1.raw.json'
        fd = os.open(raw_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        body = json.loads(raw)
        p.create(O / f'parent_direct_{name}_HTTP_receipt_v1.json', {
            'started_utc': start, 'completed_utc': now(), 'method': 'POST', 'url': url,
            'status': status, 'headers': headers, 'original_owner': owner,
            'request_path': str(request_path), 'request_sha256': p.sha(request_path),
            'raw_response_path': str(raw_path), 'raw_response_sha256': p.sha(raw_path), 'response': body})
        live = w()
        p.create(O / f'parent_{name}_selected_after_v1.json', {'observed_live': live, 'selected': w.selected})
        assert witness.stable(before['selected']) == witness.stable(w.selected)
        print(json.dumps({'request': name, 'HTTP': status, 'request_id': body.get('id'),
            'usage': body.get('usage'), 'actual_fresh_scores_not_historical': True}), flush=True)


if __name__ == '__main__':
    main()

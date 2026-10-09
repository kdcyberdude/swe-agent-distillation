"""Create-only original service/request functions under fresh paired identities."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_observer_profile_service_resume_20261009 as prior
import grpo31_ACTING_action_journal_core_resume_20261009 as d

SITE = Path(__file__).with_name('grpo31-ACTING-action-journal-site-v1')
IDENTITIES = {'control':'RESUMACTJOURNALCTOCT09V1', 'journal':'RESUMACTJOURNALCANDOCT09V1'}
PORTS = {'control':8094, 'journal':8095}
private_tmp = prior.private_tmp


def source_pins():
    packet = d.read(d.PLAN)
    return {**packet['source_sha256'], str(d.PLAN.relative_to(d.ROOT)):d.sha(d.PLAN)}


def runtime_admission(mode):
    path = Path(__file__).with_name('grpo31-ACTING-action-journal-runtime-preparation-v1.json')
    plan = d.read(path)
    return dict(schema='ACTING_action_journal_runtime_admission_v1', root_authorized_once=True,
        held_preparation_sha256=d.sha(path), mode=mode, request_body_sha256=plan['request_body_sha256'],
        fresh_service_required=True)


namespace = dict(prior.namespace, d=d, SITE=SITE, source_pins=source_pins, __file__=str(Path(__file__).resolve()))
_build = FunctionType(prior._build.__code__, namespace, prior._build.__name__, prior._build.__defaults__, prior._build.__closure__)
for name in ('worker', 'owned', 'request'):
    function = getattr(prior, name)
    namespace[name] = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
worker, owned, request = (namespace[name] for name in ('worker', 'owned', 'request'))


def build(role, identity, port, authorized=False):
    modes = [mode for mode, value in IDENTITIES.items() if value == identity]
    d.require(len(modes) == 1 and role == 'actor' and port == PORTS[modes[0]], 'Exact fresh original PP1 role')
    mode = modes[0]; value = _build(role, identity, port, authorized)
    value['resource_request']['timeout_seconds'] = 600
    value['acting_observer_profile_mode'] = mode
    runtime = json.dumps(runtime_admission(mode), sort_keys=True, allow_nan=False).encode()+b'\n'
    value['acting_observer_profile_admission'] = dict(path=str(Path(value['resource_request']['artifact_root'])/'profile-runtime-admission-v1.json'), sha256=hashlib.sha256(runtime).hexdigest())
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker', action='store_true'); parser.add_argument('--manifest', type=Path)
    args = parser.parse_args(); d.require(args.worker and args.manifest, 'Explicit actual service manifest'); worker(args.manifest.resolve())
